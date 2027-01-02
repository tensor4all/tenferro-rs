//! Tensor-boundary adapters; numerical plans and scheduling belong to cpueinsum.

mod l1;
mod prepared;
#[cfg(test)]
mod tests;
mod workspaces;
pub(crate) use l1::DotL1;
pub use prepared::{DotLayout, PreparedDot};
pub use workspaces::ContractionWorkspaces;

use crate::buffer_pool::{BufferPool, PoolScalar};
use cpueinsum::tcontract::{
    api::{DotGeneral, LayoutSpec, OperandSpec, Problem},
    FaerLimit, PlanConfig,
};
use cpueinsum::{ArenaProvider, Exec, SliceAccumulationSource};
use std::any::Any;
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use tenferro_cpu_basic::PooledUninitOutput;
use tenferro_tensor::{
    ContractionScalar, DotGeneralAccumulation, DotGeneralConfig, Tensor, TensorRead, TensorView,
    TensorViewMut, TensorWrite, TypedTensorView, TypedTensorViewMut,
};
use threadteam::HostClass;
use tinyvec::TinyVec;

use cpueinsum::BinaryPlan;

#[cfg(test)]
thread_local! {
    static LAST_FAER: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Whether the last recorded contraction ran tcontract's faer route.
#[cfg(test)]
pub(crate) fn take_last_route_was_faer() -> Option<bool> {
    LAST_FAER.with(|last| last.replace(None))
}

#[cfg(any(test, feature = "route-report"))]
thread_local! {
    /// Algorithm and selection reason of the last prepared plan.
    static LAST_PLAN_ROUTE: std::cell::Cell<
        Option<(
            cpueinsum::tcontract::Algorithm,
            cpueinsum::tcontract::Reason,
        )>,
    > = const { std::cell::Cell::new(None) };
}

/// The algorithm and selection reason of the last contraction plan prepared on
/// this thread, and clears the record.
///
/// Test and host-check support, behind the off-by-default `route-report`
/// feature, mirroring the `ledger` accessors. `examples/route_faerlimit.rs`
/// prints it to check which driver a host class and a thread budget select.
/// The record is written whenever a plan is prepared, which a cached plan is
/// not, so a read with nothing prepared in between returns `None`; a read that
/// skips the `None` case reports the previous plan's route.
#[cfg(any(test, feature = "route-report"))]
#[doc(hidden)]
pub fn take_last_plan_route() -> Option<(
    cpueinsum::tcontract::Algorithm,
    cpueinsum::tcontract::Reason,
)> {
    LAST_PLAN_ROUTE.with(|last| last.replace(None))
}

/// The route a contraction took on its last execution, plan-cache hit or miss.
///
/// `take_last_plan_route` is written when a plan is *built*, so a cached plan
/// leaves it empty. This record is written on every execution (#2745), so a
/// table entry that fires on the wrong side on some host stays visible.
/// Written by `dot_general` (general and L1-table paths) and by
/// `PreparedDot::execute_in`; the n-ary `ContractionWorkspaces` path does not
/// write it.
#[cfg(any(test, feature = "route-report"))]
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DotRoute {
    /// The strategy the plan selected.
    pub algorithm: cpueinsum::tcontract::Algorithm,
    /// The rule that selected it.
    pub reason: cpueinsum::tcontract::Reason,
    /// `Some(n)` when the faer route runs its fixed-size `n x n` batched
    /// kernel instead of one general GEMM per item; read from tcontract's
    /// `PlanReport::small_gemm`, not mirrored here.
    pub fixed_kernel: Option<usize>,
    /// The numerical route the execution reported (`None` until it succeeds).
    /// tcontract names no separate direct-SIMD route: a fixed-size kernel runs
    /// under `ExecutionRoute::Faer`, so `fixed_kernel` is what tells them apart.
    pub execution: Option<cpueinsum::ExecutionRoute>,
}

#[cfg(any(test, feature = "route-report"))]
thread_local! {
    static LAST_DOT_ROUTE: std::cell::Cell<Option<DotRoute>> = const { std::cell::Cell::new(None) };
}

/// The route of the last contraction executed on this thread, and clears it.
///
/// Unlike [`take_last_plan_route`] this is recorded on every successful
/// binary-dot execution, including plan-cache hits and prepared replays; the
/// n-ary `ContractionWorkspaces` path does not record it.
#[cfg(any(test, feature = "route-report"))]
#[doc(hidden)]
pub fn take_last_dot_route() -> Option<DotRoute> {
    LAST_DOT_ROUTE.with(|last| last.replace(None))
}

#[cfg(any(test, feature = "route-report"))]
fn record_dot_route<T: cpueinsum::Scalar>(plan: &BinaryPlan<T>) {
    use cpueinsum::tcontract::SmallGemm;
    let report = plan.report();
    let fixed_kernel = match report.small_gemm {
        SmallGemm::Kernel { n } => Some(n),
        _ => None,
    };
    LAST_DOT_ROUTE.with(|last| {
        last.set(Some(DotRoute {
            algorithm: report.algorithm,
            reason: report.reason,
            fixed_kernel,
            execution: None,
        }))
    });
}

/// Attach the execution's route to the record written before it ran.
#[cfg(any(test, feature = "route-report"))]
fn record_execution_route(route: cpueinsum::ExecutionRoute) {
    LAST_DOT_ROUTE.with(|last| {
        if let Some(mut record) = last.get() {
            record.execution = Some(route);
            last.set(Some(record));
        }
    });
}

#[cfg(test)]
fn record_contraction_route(route: cpueinsum::ExecutionRoute) {
    LAST_FAER.with(|last| last.set(Some(matches!(route, cpueinsum::ExecutionRoute::Faer))));
}

pub(crate) trait Scalar: PoolScalar + cpueinsum::Scalar {}
impl<T: PoolScalar + cpueinsum::Scalar> Scalar for T {}

/// Translate a lower numerical failure, keeping a typed route decline distinct.
///
/// A lower `Unsupported`/declined step is the lower library refusing a route it
/// owns, not a tenferro backend failure, so it maps to `Unsupported` while the
/// lower typed error is preserved as the source (not formatted into a string).
pub(crate) trait LowerContractionError {
    fn into_crate_error(self, op: &'static str) -> crate::Error;
}

/// A bare tcontract API failure already carries the same decline classification.
impl LowerContractionError for cpueinsum::tcontract::Error {
    fn into_crate_error(self, op: &'static str) -> crate::Error {
        if self.is_unsupported() {
            return tenferro_tensor::Error::extension(
                op,
                "contraction",
                tenferro_tensor::ErrorKind::Unsupported,
                self,
            );
        }
        crate::Error::backend_source(op, self)
    }
}

impl LowerContractionError for cpueinsum::Error {
    fn into_crate_error(self, op: &'static str) -> crate::Error {
        // A caller-owned arena shortage is a runtime-state failure and keeps its
        // typed `cpueinsum` source rather than becoming a text-only backend error.
        if let cpueinsum::Error::Workspace { .. } = &self {
            return crate::Error::runtime_state_source(op, self);
        }
        let declined = matches!(
            &self,
            cpueinsum::Error::Contract { source, .. } if source.is_unsupported()
        );
        if declined {
            return tenferro_tensor::Error::extension(
                op,
                "contraction",
                tenferro_tensor::ErrorKind::Unsupported,
                self,
            );
        }
        crate::Error::backend_source(op, self)
    }
}

/// How an engine places its work.
enum Placement {
    /// No pool: every operation runs on the calling thread. A caller-built pool
    /// of one worker is dropped at construction and lands here too: its tokens
    /// would have a budget of one and never dispatch, so the pool bought
    /// nothing but a retained worker.
    Serial,
    /// A one-worker pool kept for its explicit CPU-set pinning and restricted
    /// topology (for example a single-CPU NUMA node from
    /// [`CpuEngine::per_numa_node`](crate::CpuEngine::per_numa_node)): its
    /// budget is one (`has_team() == false`), and its tokens are minted from
    /// the pool so inline entries pin to the node's CPU and
    /// [`CpuEngine::topology`](crate::CpuEngine::topology) exposes the node's
    /// restricted topology.
    PinnedSerial(Box<threadteam::Pool>),
    /// A pool of two or more workers, moved into a [`threadteam::Team`]: the
    /// members stay reserved for the engine's lifetime, so every parallel
    /// region (the strided kernels, tcontract batches, faer's `Par::Team`) is a
    /// team section and no work goes through Rayon.
    Team(Box<threadteam::Team>),
}

// Exactly one retained workspace per engine, kept together with the pool (or
// team) it serves. The engine starts no task of its own; placement is the
// `threadteam::Exec` token it mints for each operation.
//
// An engine is single-threaded by contract: operations take `&mut CpuEngine`,
// and the token minted for an operation borrows the team exclusively through
// `Team::exec_mut`. A second token cannot exist while it lives, so no leader
// gate, thread id, or Condvar is involved; the team's setup is deferred until
// the token first enters with two or more participants.
pub(crate) struct ExecutionResources {
    placement: Placement,
    /// The pool's dispatch costs (host default without a pool), kept for the
    /// public dispatch-cost query.
    costs: threadteam::DispatchCosts,
    /// Scratch for every token of this engine, serial or team.
    workspace: ArenaProvider,
    pub(crate) nary: ContractionWorkspaces,
    /// Reads canonicalized out of a view through `to_contiguous_read`, which is
    /// the operand staging copy a read hook must not make. Counted so a
    /// regression test can assert that a read hook stages nothing.
    read_stagings: AtomicU64,
    /// Ledger roots of the tokens minted since the last
    /// [`ExecutionResources::take_ledger_roots`] (test support).
    #[cfg(feature = "ledger")]
    ledger_roots: std::sync::Mutex<Vec<u64>>,
}
impl fmt::Debug for ExecutionResources {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ContractionResources")
            .field("threads", &self.thread_budget())
            .field("workspace", &self.workspace().stats())
            .finish()
    }
}
#[cfg(test)]
struct TeamReservationTestState {
    budget: std::time::Duration,
    pause: std::time::Duration,
    remaining_failures: Option<usize>,
    reason: threadteam::Refused,
    warnings: std::sync::Arc<std::sync::Mutex<Vec<String>>>,
}

#[cfg(test)]
thread_local! {
    static TEAM_RESERVATION_TEST_HOOK: std::cell::RefCell<Option<TeamReservationTestState>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
pub(crate) struct TeamReservationTestGuard {
    warnings: std::sync::Arc<std::sync::Mutex<Vec<String>>>,
}

#[cfg(test)]
impl TeamReservationTestGuard {
    pub(crate) fn install(
        budget: std::time::Duration,
        pause: std::time::Duration,
        fail_attempts: Option<usize>,
        reason: threadteam::Refused,
    ) -> Self {
        let warnings = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let state = TeamReservationTestState {
            budget,
            pause,
            remaining_failures: fail_attempts,
            reason,
            warnings: std::sync::Arc::clone(&warnings),
        };
        TEAM_RESERVATION_TEST_HOOK.with(|slot| {
            let prev = slot.borrow_mut().replace(state);
            assert!(
                prev.is_none(),
                "nested TeamReservationTestGuard on the same thread"
            );
        });
        Self { warnings }
    }

    pub(crate) fn warnings(&self) -> Vec<String> {
        self.warnings
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }
}

#[cfg(test)]
impl Drop for TeamReservationTestGuard {
    fn drop(&mut self) {
        TEAM_RESERVATION_TEST_HOOK.with(|slot| {
            *slot.borrow_mut() = None;
        });
    }
}

#[cfg(test)]
pub(crate) fn emit_team_reservation_warning(message: &str) {
    let captured = TEAM_RESERVATION_TEST_HOOK.with(|slot| {
        if let Some(state) = slot.borrow().as_ref() {
            state
                .warnings
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push(message.to_owned());
            true
        } else {
            false
        }
    });
    if !captured {
        eprintln!("{message}");
    }
}

#[cfg(not(test))]
pub(crate) fn emit_team_reservation_warning(message: &str) {
    eprintln!("{message}");
}

pub(crate) fn format_team_reservation_warning(error: &crate::TeamReservationError) -> String {
    format!(
        "tenferro-cpu: CpuEngine::new could not reserve a team of {width} workers within {elapsed:.2?} \
         ({reason}); falling back to serial execution (has_team() == false, num_threads() == 1). \
         Use CpuEngine::try_new to handle reservation failure as an error.",
        width = error.requested_width(),
        elapsed = error.elapsed(),
        reason = error.reason(),
    )
}

#[cfg(test)]
fn reserve_team_budget_and_pause(
    default_budget: std::time::Duration,
    default_pause: std::time::Duration,
) -> (std::time::Duration, std::time::Duration) {
    TEAM_RESERVATION_TEST_HOOK.with(|slot| {
        slot.borrow()
            .as_ref()
            .map_or((default_budget, default_pause), |state| {
                (state.budget, state.pause)
            })
    })
}

#[cfg(not(test))]
fn reserve_team_budget_and_pause(
    default_budget: std::time::Duration,
    default_pause: std::time::Duration,
) -> (std::time::Duration, std::time::Duration) {
    (default_budget, default_pause)
}

#[cfg(test)]
fn attempt_into_team(
    pool: threadteam::Pool,
    width: usize,
) -> std::result::Result<threadteam::Team, (threadteam::Pool, threadteam::Refused)> {
    let forced_refusal = TEAM_RESERVATION_TEST_HOOK.with(|slot| {
        let mut guard = slot.borrow_mut();
        let state = guard.as_mut()?;
        match &mut state.remaining_failures {
            None => Some(state.reason),
            Some(0) => None,
            Some(remaining) => {
                *remaining -= 1;
                Some(state.reason)
            }
        }
    });
    if let Some(reason) = forced_refusal {
        return Err((pool, reason));
    }
    pool.into_team(width).map_err(|refused| {
        let reason = refused.reason();
        (refused.into_pool(), reason)
    })
}

#[cfg(not(test))]
fn attempt_into_team(
    pool: threadteam::Pool,
    width: usize,
) -> std::result::Result<threadteam::Team, (threadteam::Pool, threadteam::Refused)> {
    pool.into_team(width).map_err(|refused| {
        let reason = refused.reason();
        (refused.into_pool(), reason)
    })
}

/// Maximum time [`ExecutionResources::try_new`] retries [`threadteam::Pool::into_team`]
/// before declaring reservation failure.
///
/// Rationale: a [`threadteam::Pool`]'s default per-attempt acquisition timeout is 2 ms,
/// so a reservation requested immediately after worker startup or under transient host
/// load can be refused briefly even on a healthy pool. Retrying for up to 10 seconds
/// (matching the acquisition timeout used by the provider test suites) absorbs transient
/// contention so measurements and production runs do not degrade to serial execution on
/// a momentary stall, while keeping the wait bounded when the pool genuinely cannot be
/// reserved.
const TEAM_RESERVATION_BUDGET: std::time::Duration = std::time::Duration::from_secs(10);

/// Sleep interval between consecutive [`threadteam::Pool::into_team`] retry attempts.
const TEAM_RESERVATION_PAUSE: std::time::Duration = std::time::Duration::from_millis(5);

impl ExecutionResources {
    fn from_parts(costs: threadteam::DispatchCosts, placement: Placement) -> Self {
        Self {
            costs,
            placement,
            workspace: ArenaProvider::new(),
            nary: ContractionWorkspaces::default(),
            read_stagings: AtomicU64::new(0),
            #[cfg(feature = "ledger")]
            ledger_roots: std::sync::Mutex::new(Vec::new()),
        }
    }

    /// Best-effort construction: take over `pool`, or run serially without one.
    ///
    /// A pool of two or more workers becomes a team. When its members cannot
    /// all be reserved within [`TEAM_RESERVATION_BUDGET`], this emits one
    /// diagnostic warning to `stderr`, drops the pool, and returns a serial
    /// resource set (never through Rayon) with [`ExecutionResources::thread_budget`]
    /// equal to one.
    pub(crate) fn new(pool: Option<threadteam::Pool>) -> Self {
        match Self::try_new(pool) {
            Ok(resources) => resources,
            Err(error) => {
                let costs = error.pool_dispatch_costs();
                emit_team_reservation_warning(&format_team_reservation_warning(&error));
                drop(error);
                Self::from_parts(costs, Placement::Serial)
            }
        }
    }

    /// Strict construction: take over `pool`, returning [`crate::TeamReservationError`]
    /// (with the pool intact) if a multi-worker pool cannot be reserved within
    /// [`TEAM_RESERVATION_BUDGET`].
    ///
    /// `None` and one-worker pools require no team reservation and always succeed
    /// with `Placement::Serial`.
    pub(crate) fn try_new(
        pool: Option<threadteam::Pool>,
    ) -> std::result::Result<Self, crate::TeamReservationError> {
        let costs = pool
            .as_ref()
            .map_or_else(threadteam::DispatchCosts::host_default, |pool| {
                pool.dispatch_costs()
            });
        let placement = match pool {
            Some(pool) if pool.width().get() > 1 => {
                Placement::Team(Box::new(Self::reserve_team(pool)?))
            }
            None | Some(_) => Placement::Serial,
        };
        Ok(Self::from_parts(costs, placement))
    }

    /// Take over a pool built with explicit CPU pinning (such as a per-NUMA-node
    /// pool), retaining a one-worker pool so its CPU-set pinning and restricted
    /// topology are preserved instead of dropping to unpinned serial execution.
    ///
    /// Returns `None` when a pool of two or more workers cannot reserve its
    /// team within the retry budget: falling back to unpinned
    /// [`Placement::Serial`] would discard the CPU set the caller pinned, so the
    /// refusal is reported instead.
    pub(crate) fn new_pinned(pool: threadteam::Pool) -> Option<Self> {
        let costs = pool.dispatch_costs();
        let placement = if pool.width().get() > 1 {
            Placement::Team(Box::new(Self::reserve_team(pool).ok()?))
        } else {
            Placement::PinnedSerial(Box::new(pool))
        };
        Some(Self::from_parts(costs, placement))
    }

    /// Reserve every member of `pool` for the engine, retrying for up to
    /// [`TEAM_RESERVATION_BUDGET`] (10 seconds) with [`TEAM_RESERVATION_PAUSE`]
    /// (5 ms) between refusals.
    ///
    /// Each refusal from [`threadteam::Pool::into_team`] returns the pool intact,
    /// so retries reuse the same pool and an exhausted budget hands the pool back
    /// inside [`crate::TeamReservationError`].
    fn reserve_team(
        mut pool: threadteam::Pool,
    ) -> std::result::Result<threadteam::Team, crate::TeamReservationError> {
        let (budget, pause) =
            reserve_team_budget_and_pause(TEAM_RESERVATION_BUDGET, TEAM_RESERVATION_PAUSE);
        let width = pool.width().get();
        let start = std::time::Instant::now();
        let deadline = start + budget;
        loop {
            match attempt_into_team(pool, width) {
                Ok(team) => return Ok(team),
                Err((returned, reason)) => {
                    pool = returned;
                    let now = std::time::Instant::now();
                    if now >= deadline {
                        return Err(crate::TeamReservationError::new(
                            pool,
                            width,
                            now.saturating_duration_since(start),
                            reason,
                        ));
                    }
                }
            }
            std::thread::sleep(pause);
        }
    }

    pub(crate) fn count_read_staging(&self) {
        self.read_stagings.fetch_add(1, Ordering::Relaxed);
    }

    /// Views canonicalized by `to_contiguous_read` since construction.
    #[cfg(test)]
    pub(crate) fn read_stagings(&self) -> u64 {
        self.read_stagings.load(Ordering::Relaxed)
    }

    pub(crate) fn retained_bytes(&self) -> usize {
        self.workspace().retained_bytes()
    }
    pub(crate) fn trim(&self) {
        use cpueinsum::WorkspaceProvider;
        self.workspace().trim();
    }
    #[cfg(test)]
    pub(crate) fn retention_guard(&self, max_bytes: usize) -> WorkspaceRetention<'_> {
        WorkspaceRetention {
            arena: self.workspace(),
            max_bytes,
        }
    }
    /// Number of participants of the engine's team (its pool width), or one.
    pub(crate) fn thread_budget(&self) -> std::num::NonZeroUsize {
        match &self.placement {
            Placement::Serial | Placement::PinnedSerial(_) => std::num::NonZeroUsize::MIN,
            Placement::Team(team) => team.size(),
        }
    }
    /// Dispatch costs of the owned pool, for decisions made before a token exists.
    pub(crate) fn dispatch_costs(&self) -> &threadteam::DispatchCosts {
        &self.costs
    }
    pub(crate) fn workspace(&self) -> &ArenaProvider {
        &self.workspace
    }
    /// Whether the engine holds a reserved team.
    pub(crate) fn has_team(&self) -> bool {
        matches!(self.placement, Placement::Team(_))
    }
    /// The topology of the engine's owned pool, or `None` when no pool is held.
    pub(crate) fn topology(&self) -> Option<&threadteam::Topology> {
        match &self.placement {
            Placement::Serial => None,
            Placement::PinnedSerial(pool) => Some(pool.topology()),
            Placement::Team(team) => Some(team.pool().topology()),
        }
    }

    /// Mint the one provider bundle of an operation: exclusive access to the
    /// engine's team at full budget, the workspace, and `policy`. A serial
    /// engine mints a budget-one token and never dispatches.
    ///
    /// A reserved team is entered through [`threadteam::Team::exec_mut`]: the
    /// `&mut self` borrow is the exclusion (no leader gate, thread id, or
    /// Condvar), and the team setup is deferred until the token first enters
    /// with two or more participants. A width-1 operation therefore runs inline
    /// without activating the team. Nested or concurrent token requests cannot
    /// exist while this token lives; the engine's `&mut` entry already
    /// serializes callers.
    pub(crate) fn exec(&mut self, policy: crate::CpuBatchPolicy) -> Exec<'_> {
        mint_exec(
            &mut self.placement,
            &self.workspace,
            policy,
            #[cfg(feature = "ledger")]
            &self.ledger_roots,
        )
    }

    /// Mint the operation's token and its workspace-retention guard together,
    /// splitting the resource borrows so the token can borrow the placement
    /// mutably while the guard and the token both read the workspace.
    pub(crate) fn exec_with_retention(
        &mut self,
        policy: crate::CpuBatchPolicy,
        max_bytes: usize,
    ) -> (WorkspaceRetention<'_>, Exec<'_>) {
        let retention = WorkspaceRetention {
            arena: &self.workspace,
            max_bytes,
        };
        let exec = mint_exec(
            &mut self.placement,
            &self.workspace,
            policy,
            #[cfg(feature = "ledger")]
            &self.ledger_roots,
        );
        (retention, exec)
    }

    /// Split the resource borrows for a guarded entry: the optional retention
    /// guard and a lens over the placement, workspace and N-ary scratch.
    pub(crate) fn lens_with_optional_retention(
        &mut self,
        max_bytes: Option<usize>,
    ) -> (Option<WorkspaceRetention<'_>>, ResourceLens<'_>) {
        let Self {
            placement,
            workspace,
            nary,
            #[cfg(feature = "ledger")]
            ledger_roots,
            ..
        } = self;
        let retention = max_bytes.map(|max_bytes| WorkspaceRetention {
            arena: workspace,
            max_bytes,
        });
        let lens = ResourceLens {
            placement,
            workspace,
            nary,
            #[cfg(feature = "ledger")]
            ledger_roots,
        };
        (retention, lens)
    }

    /// Ledger roots of every token minted since the previous call.
    #[cfg(feature = "ledger")]
    pub(crate) fn take_ledger_roots(&self) -> Vec<u64> {
        std::mem::take(
            &mut *self
                .ledger_roots
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
        )
    }
}

/// Mint a token over the engine's placement without touching any team gate:
/// a reserved team uses its exclusive entry, whose setup is deferred to the
/// first multi-participant dispatch.
fn mint_exec<'a>(
    placement: &'a mut Placement,
    workspace: &'a ArenaProvider,
    policy: crate::CpuBatchPolicy,
    #[cfg(feature = "ledger")] ledger_roots: &std::sync::Mutex<Vec<u64>>,
) -> Exec<'a> {
    let exec = match placement {
        Placement::Serial => Exec::serial_with_workspace(workspace),
        Placement::PinnedSerial(pool) => {
            let token = match threadteam::Exec::new(pool, 1) {
                Ok(token) => token,
                Err(_) => unreachable!("1 is a non-zero execution budget"),
            };
            Exec::from_token(token, Some(workspace), cpueinsum::BatchPolicy::default())
        }
        Placement::Team(team) => {
            let token = team.exec_mut(team.size().get());
            Exec::from_token(token, Some(workspace), cpueinsum::BatchPolicy::default())
        }
    }
    .with_batch_policy(policy);
    #[cfg(feature = "ledger")]
    if let Some(root) = exec.token_ref().ledger_root() {
        ledger_roots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(root);
    }
    exec
}

/// A split borrow of the engine resources for a guarded entry. The token minted
/// from it borrows only the placement mutably and the workspace immutably, so
/// the N-ary scratch and retention guard stay usable for the same call.
pub(crate) struct ResourceLens<'a> {
    placement: &'a mut Placement,
    workspace: &'a ArenaProvider,
    nary: &'a ContractionWorkspaces,
    #[cfg(feature = "ledger")]
    ledger_roots: &'a std::sync::Mutex<Vec<u64>>,
}

impl<'a> ResourceLens<'a> {
    pub(crate) fn workspace(&self) -> &'a ArenaProvider {
        self.workspace
    }

    pub(crate) fn nary(&self) -> &'a ContractionWorkspaces {
        self.nary
    }

    pub(crate) fn exec(&mut self, policy: crate::CpuBatchPolicy) -> Exec<'_> {
        mint_exec(
            self.placement,
            self.workspace,
            policy,
            #[cfg(feature = "ledger")]
            self.ledger_roots,
        )
    }
}

pub(crate) struct WorkspaceRetention<'a> {
    arena: &'a ArenaProvider,
    max_bytes: usize,
}
impl Drop for WorkspaceRetention<'_> {
    fn drop(&mut self) {
        use cpueinsum::WorkspaceProvider;
        if self.max_bytes != usize::MAX && self.arena.retained_bytes() > self.max_bytes {
            self.arena.trim();
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Layout {
    dims: TinyVec<[usize; 8]>,
    strides: TinyVec<[isize; 8]>,
    offset: isize,
}
impl Layout {
    fn new(dims: &[usize], strides: &[isize], offset: isize) -> Self {
        Self {
            dims: dims.into(),
            strides: strides.into(),
            offset,
        }
    }
    fn spec(&self) -> crate::Result<OperandSpec> {
        LayoutSpec::new(&self.dims, &self.strides, self.offset)
            .map(OperandSpec::new)
            .map_err(|error| error.into_crate_error("dot_general"))
    }
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Key {
    dtype: cpueinsum::tcontract::api::DType,
    lhs: Layout,
    rhs: Layout,
    out: Layout,
    lhs_conj: bool,
    rhs_conj: bool,
    /// The execution token's thread budget when the plan was prepared.
    ///
    /// Plans are not re-selected per call, and one `CpuPlanCache` may be shared
    /// by engines of different widths, so the budget is part of the key.
    budget: usize,
}

/// A borrowed [`Key`]: what a lookup compares against a stored entry without
/// building the owned key (three `Layout`s, up to six heap-capable vectors).
/// The owned key is built only when a miss stores a new entry.
#[derive(Clone, Copy)]
struct LayoutRef<'a> {
    dims: &'a [usize],
    strides: &'a [isize],
    offset: isize,
}
impl LayoutRef<'_> {
    fn matches(&self, layout: &Layout) -> bool {
        self.dims == &layout.dims[..]
            && self.strides == &layout.strides[..]
            && self.offset == layout.offset
    }
    fn spec(&self) -> crate::Result<OperandSpec> {
        LayoutSpec::new(self.dims, self.strides, self.offset)
            .map(OperandSpec::new)
            .map_err(|error| error.into_crate_error("dot_general"))
    }
    fn to_owned_layout(self) -> Layout {
        Layout::new(self.dims, self.strides, self.offset)
    }
}
#[derive(Clone, Copy)]
pub(crate) struct KeyRef<'a> {
    dtype: cpueinsum::tcontract::api::DType,
    lhs: LayoutRef<'a>,
    rhs: LayoutRef<'a>,
    out: LayoutRef<'a>,
    lhs_conj: bool,
    rhs_conj: bool,
    budget: usize,
}
impl KeyRef<'_> {
    fn matches(&self, key: &Key) -> bool {
        self.dtype == key.dtype
            && self.lhs_conj == key.lhs_conj
            && self.rhs_conj == key.rhs_conj
            && self.budget == key.budget
            && self.lhs.matches(&key.lhs)
            && self.rhs.matches(&key.rhs)
            && self.out.matches(&key.out)
    }
    fn to_key(self) -> Key {
        Key {
            dtype: self.dtype,
            lhs: self.lhs.to_owned_layout(),
            rhs: self.rhs.to_owned_layout(),
            out: self.out.to_owned_layout(),
            lhs_conj: self.lhs_conj,
            rhs_conj: self.rhs_conj,
            budget: self.budget,
        }
    }
}
impl Key {
    #[cfg_attr(not(test), allow(dead_code))]
    fn as_key_ref(&self) -> KeyRef<'_> {
        fn layout(l: &Layout) -> LayoutRef<'_> {
            LayoutRef {
                dims: &l.dims,
                strides: &l.strides,
                offset: l.offset,
            }
        }
        KeyRef {
            dtype: self.dtype,
            lhs: layout(&self.lhs),
            rhs: layout(&self.rhs),
            out: layout(&self.out),
            lhs_conj: self.lhs_conj,
            rhs_conj: self.rhs_conj,
            budget: self.budget,
        }
    }
}

/// The `FaerLimit` for a thread budget.
///
/// tcontract's default (`c64: Some(1 << 17)`) sends c64 to its packed driver
/// above that volume. At a thread budget of one a `native` build lifts the c64
/// bound on **every** host: that is the maintainer's ruling (tenferro-rs#2524),
/// restoring the rule 0.9.0 had, and it is a policy stated as a budget condition
/// rather than a claim that the packed driver loses everywhere.
///
/// The measurements do not cover every class. On AVX2 the packed driver lost in
/// all 46 cells (packed/faer 1.08 to 2.13, EPYC 7763, Zen 3, tcontract-rs#156);
/// the `8x141 * 141x282` c64 cell that reads 170 us against 82 us was measured
/// on AVX-512 (Ryzen AI 9 HX 470, tensor4all-rs#1040), and on a budget-one M5 Max
/// the same issue records the packed driver *faster*: `8x141x282` 56.7 vs 68.0 us,
/// `16x141x282` 97.3 vs 125.3 us and `141x282 * 282x141` 777 vs 938 us for packed
/// against `FaerLimit::NONE`. #2415 narrowed the lift to `x86_64-avx2`
/// from the AVX2 cells; a narrowing that returns has to arrive as a documented,
/// measured exception per host class, and the test in `contraction/tests.rs`
/// reaches its host list through an exhaustive `match`, so a variant added to
/// `threadteam` fails to compile there instead of going untested.
///
/// * Every wider budget keeps the default, where the packed driver's
///   partitioning is what is wanted: tcontract reports packed winning 18 of 79
///   groups at four threads.
/// * Only c64 is bounded by default, so f32, f64 and c32 are unchanged on every
///   host, and a lifted bound changes c64 last bits above `1 << 17` only (faer's
///   accumulation order instead of the packed driver's).
///
/// `host` is deliberately unused in the body and kept in the signature: the
/// enumerated test calls this once per variant.
fn default_faer_limit(_host: HostClass, budget: usize) -> FaerLimit {
    let limit = PlanConfig::default().faer_limit;
    // A budget of one is the serial engine.
    if budget == 1 {
        FaerLimit { c64: None, ..limit }
    } else {
        limit
    }
}

/// The plan configuration for a host class and a thread budget.
///
/// See [`default_faer_limit`] for which combinations move the c64 bound.
fn plan_config(host: HostClass, budget: usize) -> PlanConfig {
    PlanConfig {
        faer_limit: default_faer_limit(host, budget),
        ..PlanConfig::default()
    }
}
struct CachedBinary {
    key: Key,
    config: DotGeneralConfig,
    plan: Arc<dyn Any + Send + Sync>,
    /// `BinaryPlan::retained_bytes` of `plan`, read once when it was stored: the
    /// plan header plus the heap behind it, scatter tables included.
    plan_bytes: usize,
    /// `BinaryCache::tick` at the last hit or store; the least value is the LRU plan.
    last_used: u64,
}

/// Default byte bound on the lower plans a contraction cache retains: 1 GiB.
///
/// The plan bytes are each plan's own `retained_bytes`: the header, its
/// metadata heaps and its scatter maps, which are O(rank) since
/// tcontract-rs#222. A plan is a few KiB even for a two-qubit gate on a
/// 26-qubit complex64 state (the eight-plan reproducer of tenferro-rs#2742
/// reports 683,680 B including the slot table), so the 1 GiB default is a
/// safety cap that ordinary workloads do not reach.
pub(crate) const DEFAULT_BINARY_CACHE_LIMIT_BYTES: usize = 1 << 30;

pub(crate) struct BinaryCache {
    slots: Vec<Option<CachedBinary>>,
    /// Sum of `plan_bytes` over the occupied slots.
    plan_bytes: usize,
    /// Bound on `plan_bytes`; see [`DEFAULT_BINARY_CACHE_LIMIT_BYTES`].
    limit_bytes: usize,
    /// Advances on every hit and store; orders the slots by recency.
    tick: u64,
    hits: u64,
    misses: u64,
    evictions: u64,
    clears: u64,
}
impl Default for BinaryCache {
    fn default() -> Self {
        Self {
            slots: Vec::new(),
            plan_bytes: 0,
            limit_bytes: DEFAULT_BINARY_CACHE_LIMIT_BYTES,
            tick: 0,
            hits: 0,
            misses: 0,
            evictions: 0,
            clears: 0,
        }
    }
}
impl fmt::Debug for BinaryCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BinaryCache")
            .field("slots", &self.slots.len())
            .finish()
    }
}
impl BinaryCache {
    pub(crate) fn clear(&mut self) {
        self.slots.clear();
        self.slots.shrink_to_fit();
        self.plan_bytes = 0;
        self.clears = self.clears.saturating_add(1);
    }
    pub(crate) fn stats(&self) -> tenferro_tensor::CacheStats {
        let mut stats = tenferro_tensor::CacheStats {
            hits: self.hits,
            misses: self.misses,
            evictions: self.evictions,
            clears: self.clears,
            retained_bytes: self.slots.capacity() * std::mem::size_of::<Option<CachedBinary>>(),
            ..Default::default()
        };
        for entry in self.slots.iter().flatten() {
            stats.entries += 1;
            // The lower plan's own report: header, metadata heaps and scatter tables.
            stats.retained_bytes = stats.retained_bytes.saturating_add(entry.plan_bytes);
            for layout in [&entry.key.lhs, &entry.key.rhs, &entry.key.out] {
                if layout.dims.is_heap() {
                    stats.retained_bytes = stats
                        .retained_bytes
                        .saturating_add(layout.dims.capacity() * std::mem::size_of::<usize>());
                }
                if layout.strides.is_heap() {
                    stats.retained_bytes = stats
                        .retained_bytes
                        .saturating_add(layout.strides.capacity() * std::mem::size_of::<isize>());
                }
            }
            for axes in [
                &entry.config.lhs_contracting_dims,
                &entry.config.rhs_contracting_dims,
                &entry.config.lhs_batch_dims,
                &entry.config.rhs_batch_dims,
            ] {
                if axes.is_heap() {
                    stats.retained_bytes = stats
                        .retained_bytes
                        .saturating_add(axes.capacity() * std::mem::size_of::<usize>());
                }
            }
        }
        stats
    }
    pub(crate) fn set_capacity(&mut self, capacity: usize) {
        self.evictions = self.evictions.saturating_add(
            self.slots
                .iter()
                .skip(capacity)
                .filter(|slot| slot.is_some())
                .count() as u64,
        );
        self.slots.truncate(capacity);
        self.slots.shrink_to(capacity);
        self.plan_bytes = self.slots.iter().flatten().map(|e| e.plan_bytes).sum();
    }

    pub(crate) fn limit_bytes(&self) -> usize {
        self.limit_bytes
    }

    /// Bound the lower plan bytes retained, evicting least recently used plans
    /// until they fit.
    pub(crate) fn set_limit_bytes(&mut self, limit_bytes: usize) {
        self.limit_bytes = limit_bytes;
        self.evict_to_limit(None);
    }

    /// Drop least recently used plans until `plan_bytes` fits the limit, never
    /// the plan in `keep`.
    fn evict_to_limit(&mut self, keep: Option<usize>) {
        while self.plan_bytes > self.limit_bytes {
            let Some(victim) = self
                .slots
                .iter()
                .enumerate()
                .filter(|(slot, _)| Some(*slot) != keep)
                .filter_map(|(slot, entry)| entry.as_ref().map(|e| (slot, e.last_used)))
                .min_by_key(|&(_, last_used)| last_used)
                .map(|(slot, _)| slot)
            else {
                return;
            };
            if let Some(entry) = self.slots[victim].take() {
                self.plan_bytes = self.plan_bytes.saturating_sub(entry.plan_bytes);
                self.evictions = self.evictions.saturating_add(1);
            }
        }
    }
    /// The plan for `key`, cached in `slot` when the slot is within `capacity`.
    ///
    /// The cache only hands out shared, immutable plans: the caller runs the
    /// returned plan after releasing whatever lock guards this cache, so two
    /// engines sharing one plan cache never wait for each other's numerical
    /// work.
    ///
    /// A miss on a slot that already holds an entry rebuilds the plan in place
    /// when that entry is exclusively owned and of the requested scalar type,
    /// so streaming different shapes through one slot allocates no new `Arc`
    /// once warm (with the native provider, whose plan build allocates nothing
    /// for ordinary GEMMs, such a miss allocates nothing at all). A plan another caller still runs, or another scalar type, is
    /// replaced by a fresh `Arc`; the plan it hands out keeps working. A failed
    /// preparation leaves the previous entry untouched. A request without a
    /// retained slot (no slot, or one beyond `capacity`) has no storage to
    /// reuse and allocates a new `Arc`.
    #[cfg(test)]
    fn plan<T: Scalar>(
        &mut self,
        slot: Option<usize>,
        capacity: usize,
        key: Key,
        config: &DotGeneralConfig,
    ) -> crate::Result<Arc<BinaryPlan<T>>> {
        Ok(self
            .plan_retained(slot, capacity, key.as_key_ref(), config)?
            .0)
    }

    /// [`BinaryCache::plan`], also reporting whether the cache kept the returned
    /// plan in a slot. A plan that alone exceeds `limit_bytes`, or a request
    /// without a slot inside `capacity`, is handed out for its call but not
    /// retained.
    pub(crate) fn plan_retained<T: Scalar>(
        &mut self,
        slot: Option<usize>,
        capacity: usize,
        key: KeyRef<'_>,
        config: &DotGeneralConfig,
    ) -> crate::Result<(Arc<BinaryPlan<T>>, bool)> {
        let prepare = || -> crate::Result<BinaryPlan<T>> {
            let lhs = if key.lhs_conj {
                key.lhs.spec()?.conj()
            } else {
                key.lhs.spec()?
            };
            let rhs = if key.rhs_conj {
                key.rhs.spec()?.conj()
            } else {
                key.rhs.spec()?
            };
            let dot = DotGeneral::new(
                &config.lhs_contracting_dims,
                &config.rhs_contracting_dims,
                &config.lhs_batch_dims,
                &config.rhs_batch_dims,
            );
            let problem = Problem::from_dot_general(key.dtype, lhs, rhs, key.out.spec()?, &dot)
                .map_err(|error| error.into_crate_error("dot_general"))?;
            let plan =
                BinaryPlan::<T>::new(&problem, &plan_config(HostClass::detect(), key.budget))
                    .map_err(|error| error.into_crate_error("dot_general"))?;
            #[cfg(any(test, feature = "route-report"))]
            LAST_PLAN_ROUTE
                .with(|last| last.set(Some((plan.report().algorithm, plan.report().reason))));
            Ok(plan)
        };
        let Some(slot) = slot.filter(|&slot| slot < capacity) else {
            return Ok((Arc::new(prepare()?), false));
        };
        let matches = self
            .slots
            .get(slot)
            .and_then(Option::as_ref)
            .is_some_and(|entry| key.matches(&entry.key) && entry.config == *config);
        if matches {
            self.hits = self.hits.saturating_add(1);
            self.tick = self.tick.wrapping_add(1);
            if let Some(entry) = self.slots[slot].as_mut() {
                entry.last_used = self.tick;
            }
        } else {
            self.misses = self.misses.saturating_add(1);
            let plan = prepare()?;
            let plan_bytes = plan.retained_bytes();
            if plan_bytes > self.limit_bytes {
                // Alone over the bound: hand it out for this call and keep nothing.
                // The slot's previous plan stays; it still fits.
                return Ok((Arc::new(plan), false));
            }
            self.tick = self.tick.wrapping_add(1);
            let last_used = self.tick;
            if self.slots.len() <= slot {
                self.slots
                    .try_reserve(slot + 1 - self.slots.len())
                    .map_err(|error| crate::Error::backend_source("dot_general", error))?;
                self.slots.resize_with(slot + 1, || None);
            }
            match self.slots[slot].as_mut() {
                // #2314: rebuild the warm slot's storage instead of allocating a
                // new `Arc` on every miss. `get_mut` fails while a caller still
                // runs the old plan, and the downcast fails for another scalar
                // type; both fall back to a fresh `Arc`, and the old one stays
                // valid for its holder.
                Some(entry) => {
                    self.plan_bytes = self.plan_bytes.saturating_sub(entry.plan_bytes);
                    entry.plan_bytes = plan_bytes;
                    entry.last_used = last_used;
                    match Arc::get_mut(&mut entry.plan)
                        .and_then(|plan| plan.downcast_mut::<BinaryPlan<T>>())
                    {
                        Some(stored) => *stored = plan,
                        None => entry.plan = Arc::new(plan),
                    }
                    entry.key = key.to_key();
                    entry.config.clone_from(config);
                }
                None => {
                    self.slots[slot] = Some(CachedBinary {
                        key: key.to_key(),
                        config: config.clone(),
                        plan: Arc::new(plan),
                        plan_bytes,
                        last_used,
                    });
                }
            }
            self.plan_bytes = self.plan_bytes.saturating_add(plan_bytes);
            self.evict_to_limit(Some(slot));
        }
        let plan = self.slots[slot]
            .as_ref()
            .map(|entry| Arc::clone(&entry.plan))
            .ok_or_else(|| {
                crate::Error::runtime_state("dot_general", "cached numerical plan slot is empty")
            })?;
        let plan = plan.downcast::<BinaryPlan<T>>().map_err(|_| {
            crate::Error::runtime_state(
                "dot_general",
                "cached numerical plan has incompatible scalar type",
            )
        })?;
        Ok((plan, true))
    }
}

fn key<'a, T: Scalar>(
    lhs: &'a TypedTensorView<'_, T>,
    rhs: &'a TypedTensorView<'_, T>,
    out: LayoutRef<'a>,
    accumulation: DotGeneralAccumulation,
    budget: usize,
) -> KeyRef<'a> {
    KeyRef {
        dtype: <T as cpueinsum::tcontract::api::Scalar>::STORAGE,
        lhs: LayoutRef {
            dims: lhs.shape(),
            strides: lhs.strides(),
            offset: lhs.offset(),
        },
        rhs: LayoutRef {
            dims: rhs.shape(),
            strides: rhs.strides(),
            offset: rhs.offset(),
        },
        out,
        lhs_conj: accumulation.lhs_conj,
        rhs_conj: accumulation.rhs_conj,
        budget,
    }
}

#[allow(clippy::too_many_arguments)]
fn initialized<T: Scalar>(
    exec: &mut Exec<'_>,
    plans: &impl BinaryPlanSource,
    slot: Option<usize>,
    lhs: &TypedTensorView<'_, T>,
    rhs: &TypedTensorView<'_, T>,
    out: &mut TypedTensorViewMut<'_, T>,
    config: &DotGeneralConfig,
    accumulation: DotGeneralAccumulation,
    alpha: T,
    beta: T,
) -> crate::Result<cpueinsum::ExecutionRoute> {
    let key = key(
        lhs,
        rhs,
        LayoutRef {
            dims: out.shape(),
            strides: out.strides(),
            offset: out.offset(),
        },
        accumulation,
        exec.budget(),
    );
    let output_offset = out.offset();
    let plan = plans.binary_plan::<T>(slot, key, config)?;
    let a = lhs.host_storage()?;
    let b = rhs.host_storage()?;
    let d = out.host_storage_mut()?;
    #[cfg(any(test, feature = "route-report"))]
    record_dot_route(&plan);
    let result = plan.execute_slices_accum(
        exec,
        alpha,
        (a, lhs.offset()),
        (b, rhs.offset()),
        beta,
        SliceAccumulationSource::Output,
        (d, output_offset),
    );
    #[cfg(test)]
    if let Ok(route) = &result {
        record_contraction_route(*route);
    }
    #[cfg(any(test, feature = "route-report"))]
    if let Ok(route) = &result {
        record_execution_route(*route);
    }
    result.map_err(|error| error.into_crate_error("dot_general"))
}

#[allow(clippy::too_many_arguments)]
fn fresh<T: Scalar>(
    exec: &mut Exec<'_>,
    buffers: &mut BufferPool,
    plans: &impl BinaryPlanSource,
    slot: Option<usize>,
    lhs: TypedTensorView<'_, T>,
    rhs: TypedTensorView<'_, T>,
    shape: tenferro_tensor::ShapeVec,
    config: &DotGeneralConfig,
    accumulation: DotGeneralAccumulation,
    alpha: T,
    beta: T,
) -> crate::Result<Tensor> {
    let strides = tenferro_tensor::col_major_strides(&shape)?;
    let key = key(
        &lhs,
        &rhs,
        LayoutRef {
            dims: &shape,
            strides: &strides,
            offset: 0,
        },
        accumulation,
        exec.budget(),
    );
    let a = lhs.host_storage()?;
    let b = rhs.host_storage()?;
    let plan = plans.binary_plan::<T>(slot, key, config)?;
    {
        {
            let mut reduction_depth = 1usize;
            for &axis in &config.lhs_contracting_dims {
                let extent = lhs.shape().get(axis).copied().ok_or_else(|| {
                    crate::Error::axis_out_of_bounds("dot_general", axis, lhs.shape().len())
                })?;
                reduction_depth = reduction_depth.saturating_mul(extent);
            }
            let mut output = PooledUninitOutput::<T>::new(buffers, shape)?;
            output.touch_fresh_pages(&mut exec.token(), reduction_depth);
            #[cfg(any(test, feature = "route-report"))]
            record_dot_route(&plan);
            let result = plan.execute_uninit_slices(
                exec,
                alpha,
                (a, lhs.offset()),
                (b, rhs.offset()),
                beta,
                SliceAccumulationSource::Absent,
                (output.as_uninit_slice_mut(), 0),
            );
            #[cfg(test)]
            if let Ok((_, route)) = &result {
                record_contraction_route(*route);
            }
            #[cfg(any(test, feature = "route-report"))]
            if let Ok((_, route)) = &result {
                record_execution_route(*route);
            }
            let result = result
                .map(|_| ())
                .map_err(|error| error.into_crate_error("dot_general"));
            result?;
            // SAFETY: BinaryPlan succeeded on MaybeUninit storage and proves complete
            // physical coverage. No initialized output reference existed before it.
            unsafe { output.assume_init_recycled() }.map(Tensor::from_typed::<T>)
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn dot_fresh(
    exec: &mut Exec<'_>,
    buffers: &mut BufferPool,
    plans: &impl BinaryPlanSource,
    slot: Option<usize>,
    lhs: TensorRead<'_>,
    rhs: TensorRead<'_>,
    config: &DotGeneralConfig,
    accumulation: DotGeneralAccumulation,
    shape: tenferro_tensor::ShapeVec,
) -> crate::Result<Tensor> {
    crate::dot_runtime::validate_dot_operands(&lhs, &rhs, config, accumulation)?;
    macro_rules! dispatch {
        ($($(#[$m:meta])* $variant:ident),*) => { match (crate::preset_view("dot_general", lhs)?, crate::preset_view("dot_general", rhs)?, accumulation.alpha, accumulation.beta) {
            $($(#[$m])* (TensorView::$variant(a), TensorView::$variant(b), ContractionScalar::$variant(alpha), ContractionScalar::$variant(beta)) =>
                fresh(exec, buffers, plans, slot, a, b, shape, config, accumulation, alpha, beta),)*
            _ => Err(crate::Error::runtime_state("dot_general", "operands and accumulation scalars must have matching supported dtypes")),
        } };
    }
    dispatch!(
        #[cfg(feature = "dtype-f32")]
        F32,
        #[cfg(feature = "dtype-f64")]
        F64,
        #[cfg(feature = "dtype-c32")]
        C32,
        #[cfg(feature = "dtype-c64")]
        C64
    )
}

fn writable_view<'a>(tensor: &'a mut Tensor, op: &'static str) -> crate::Result<TensorViewMut<'a>> {
    macro_rules! view { ($($(#[$m:meta])* $variant:ident => $ty:ty),*) => { match tensor.dtype() {
        $($(#[$m])* tenferro_tensor::DType::$variant => TensorViewMut::$variant(tensor.as_typed_mut::<$ty>()
            .ok_or_else(|| crate::Error::runtime_state(op, "incompatible typed output"))?.as_view_mut()),)*
        dtype => return Err(tenferro_cpu_basic::unsupported_dtype_or_disabled(op, dtype, crate::cpu_contraction_unsupported_dtype_message(dtype))),
    } }; }
    Ok(view!(
        #[cfg(feature = "dtype-f32")]
        F32 => f32,
        #[cfg(feature = "dtype-f64")]
        F64 => f64,
        #[cfg(feature = "dtype-c32")]
        C32 => num_complex::Complex32,
        #[cfg(feature = "dtype-c64")]
        C64 => num_complex::Complex64
    ))
}

/// Dispatch one validated contraction on the scalar type shared by the views.
#[allow(clippy::too_many_arguments)]
fn dispatch_initialized(
    exec: &mut Exec<'_>,
    plans: &impl BinaryPlanSource,
    slot: Option<usize>,
    lhs: &TensorView<'_>,
    rhs: &TensorView<'_>,
    out: &mut TensorViewMut<'_>,
    config: &DotGeneralConfig,
    accumulation: DotGeneralAccumulation,
) -> crate::Result<cpueinsum::ExecutionRoute> {
    macro_rules! dispatch {
        ($($(#[$m:meta])* $variant:ident),*) => { match (lhs, rhs, out, accumulation.alpha, accumulation.beta) {
            $($(#[$m])* (TensorView::$variant(a), TensorView::$variant(b), TensorViewMut::$variant(d), ContractionScalar::$variant(alpha), ContractionScalar::$variant(beta)) =>
                initialized(exec, plans, slot, a, b, d, config, accumulation, alpha, beta),)*
            _ => Err(crate::Error::runtime_state("dot_general", "operands and accumulation scalars must have matching supported dtypes")),
        } };
    }
    dispatch!(
        #[cfg(feature = "dtype-f32")]
        F32,
        #[cfg(feature = "dtype-f64")]
        F64,
        #[cfg(feature = "dtype-c32")]
        C32,
        #[cfg(feature = "dtype-c64")]
        C64
    )
}

/// `out += alpha * lhs . rhs + beta * out` on borrowed operands; returns the
/// numerical route the execution took (#2745).
///
/// Public signatures take the reads by value (one move at the entry); everything
/// below borrows them (#2769 D2). The one validation pass is
/// [`crate::dot_runtime::validate_dot_general`], run by the caller; its result
/// is passed in and the dtype, output-shape and scalar checks are not repeated
/// here (#2769 D3).
#[allow(clippy::too_many_arguments)]
pub(crate) fn dot_into(
    exec: &mut Exec<'_>,
    plans: &impl BinaryPlanSource,
    slot: Option<usize>,
    lhs: &TensorRead<'_>,
    rhs: &TensorRead<'_>,
    config: &DotGeneralConfig,
    accumulation: DotGeneralAccumulation,
    validated: &crate::dot_runtime::ValidatedDotGeneral<'_>,
    out: &mut TensorWrite<'_>,
) -> crate::Result<cpueinsum::ExecutionRoute> {
    debug_assert_eq!(lhs.dtype(), validated.dtype());
    debug_assert_eq!(rhs.dtype(), validated.dtype());
    debug_assert_eq!(out.dtype(), validated.dtype());
    debug_assert_eq!(accumulation.alpha.dtype(), validated.dtype());
    debug_assert_eq!(accumulation.beta.dtype(), validated.dtype());
    let (mut lhs_slot, mut rhs_slot) = (None, None);
    let lhs = crate::preset_view_ref("dot_general", lhs, &mut lhs_slot)?;
    let rhs = crate::preset_view_ref("dot_general", rhs, &mut rhs_slot)?;
    match out {
        TensorWrite::View(view) => {
            dispatch_initialized(exec, plans, slot, lhs, rhs, view, config, accumulation)
        }
        TensorWrite::Tensor(tensor) => {
            let mut view = writable_view(tensor, "dot_general")?;
            dispatch_initialized(exec, plans, slot, lhs, rhs, &mut view, config, accumulation)
        }
    }
}

/// A source of shared contraction plans, implemented by the cache that owns them.
pub(crate) trait BinaryPlanSource {
    /// [`BinaryPlanSource::binary_plan`], also reporting whether the shared cache
    /// retained the returned plan (see [`BinaryCache::plan_retained`]).
    fn binary_plan_retained<T: Scalar>(
        &self,
        slot: Option<usize>,
        key: KeyRef<'_>,
        config: &DotGeneralConfig,
    ) -> crate::Result<(Arc<BinaryPlan<T>>, bool)>;

    /// The shared contraction plan for `key`, looked up under the cache lock
    /// and returned for execution after the lock is released.
    fn binary_plan<T: Scalar>(
        &self,
        slot: Option<usize>,
        key: KeyRef<'_>,
        config: &DotGeneralConfig,
    ) -> crate::Result<Arc<BinaryPlan<T>>> {
        Ok(self.binary_plan_retained(slot, key, config)?.0)
    }

    /// The generation of the contraction family; an L1 entry is valid only for
    /// the generation it was filled under.
    fn l1_epoch(&self) -> u64;

    /// Record one call served by an L1 entry as a contraction cache hit.
    fn record_l1_hit(&self);
}

#[cfg(test)]
mod retention_tests {
    use super::*;
    use cpueinsum::WorkspaceProvider;
    #[test]
    fn retained_lower_workspace_is_trimmed_on_normal_and_unwind_exit() {
        let resources = ExecutionResources::new(None);
        {
            let _guard = resources.retention_guard(0);
            let mut team = resources.workspace().take_team(&Default::default(), 1, 1);
            team.panel(512);
            drop(team);
            assert!(resources.workspace().retained_bytes() > 0);
        }
        assert_eq!(resources.workspace().retained_bytes(), 0);
        let unwind = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = resources.retention_guard(0);
            let mut team = resources.workspace().take_team(&Default::default(), 1, 1);
            team.panel(512);
            drop(team);
            panic!("exercise workspace cleanup");
        }));
        assert!(unwind.is_err());
        assert_eq!(resources.workspace().retained_bytes(), 0);
    }
}
