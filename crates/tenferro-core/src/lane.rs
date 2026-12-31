//! Splitting one host engine into scoped engines (E4).
//!
//! The core owns what a lane is made of. The backend owns the threads: it runs
//! the lanes and gives each one a device part of its own.

use std::{
    fmt, mem,
    panic::{catch_unwind, AssertUnwindSafe},
};

use crate::{
    engine::{Device, Engine, LaneBroken, PlanCache, Usage},
    error::{panic_cause, Error},
    plan::{Leases, Plans},
    scratch::Scratch,
    storage::HostPool,
};

/// The resources of one lane of a split engine; see [`Engine::split`].
///
/// A lane has scratch of its own, which stays with the split engine for the
/// next split. It shares the host pool and the plan cache with that engine.
///
/// # Examples
///
/// ```
/// use tenferro_core::{engine::{Device, Engine, Lane}, op::Error};
/// struct Host;
/// impl Device for Host {}
/// fn is_host(lane: &mut Lane) -> Result<bool, Error> {
///     lane.run(Host, |engine| engine.target().is_host())
/// }
/// ```
pub struct Lane {
    scratch: Scratch,
    pool: HostPool,
    plans: PlanCache,
    lease_limit: usize,
    usage: Usage,
    broken: Option<String>,
}

impl Lane {
    /// Calls `f` with an engine that has `device` and the resources of this
    /// lane. The backend may call it on any thread.
    ///
    /// # Errors
    /// Returns [`Error::EngineBroken`] if `f` panics, and for every later call.
    /// The split engine is broken then too, once the split ends. It also is if
    /// the engine of this lane ends broken, wherever `f` has put it.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::{engine::{Device, Lane}, op::{apply, Error, Op, NO_INPUTS}, tensor::Tensor};
    /// struct Host;
    /// impl Device for Host {}
    /// fn compute(lane: &mut Lane, op: &impl Op) -> Result<Tensor, Error> {
    ///     lane.run(Host, |engine| apply(op, engine, NO_INPUTS))?
    /// }
    /// ```
    pub fn run<R>(
        &mut self,
        device: impl Device,
        f: impl FnOnce(&mut Engine) -> R,
    ) -> Result<R, Error> {
        if let Some(cause) = &self.broken {
            return Err(Error::EngineBroken(cause.clone()));
        }
        let own = LaneBroken::default();
        let mut engine = Engine::for_lane(
            device,
            self.pool.clone(),
            Plans::new(self.plans.clone()),
            Leases::new(self.lease_limit),
            mem::take(&mut self.scratch),
            own.clone(),
        );
        let result = catch_unwind(AssertUnwindSafe(|| f(&mut engine)));
        // `f` may have put another engine in this place. Then the lane keeps
        // the scratch of that one, which is as good, but a break of its own
        // engine counts all the same (E5).
        let (scratch, usage, broken) = engine.into_lane();
        self.scratch = scratch;
        self.usage = self.usage.and(usage);
        self.broken = own.take().or(broken);
        result.map_err(|panic| {
            let cause = panic_cause(panic);
            Error::EngineBroken(self.broken.get_or_insert(cause).clone())
        })
    }
}

impl fmt::Debug for Lane {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Lane")
            .field("scratch_bytes", &self.scratch.kept())
            .field("usage", &self.usage)
            .field("broken", &self.broken)
            .finish_non_exhaustive()
    }
}

impl Engine {
    /// Splits a host engine into `lanes` lanes for the time of `fork` (E4).
    ///
    /// This is the part of a backend. Users split a CPU engine with
    /// `with_lanes` of its crate. `fork` gets the backend `D` and the lanes and
    /// calls [`Lane::run`] on each of them, on threads that the backend already
    /// has: the core creates none. The engine is borrowed until `fork` returns.
    ///
    /// Each lane has scratch of its own, which this engine keeps for the next
    /// split and which [`Self::cache_usage`] counts. The host pool and the plan
    /// cache are shared, so their bounds hold for all lanes together. A lane
    /// starts without leased plans and drops its own at the end.
    ///
    /// The lanes are made before `fork` runs, and the engine keeps a place for
    /// the scratch of each. Check a number that comes from a user first.
    ///
    /// # Errors
    /// Returns [`Error::EngineBroken`] on a broken engine, and
    /// [`Error::Unsupported`] unless this is a host engine whose backend is a
    /// `D`; `fork` is not called then. Otherwise returns the error of `fork`.
    ///
    /// A panic in a lane or in `fork`, and a lane that ends broken, break this
    /// engine (E5). The error is then [`Error::EngineBroken`] with the cause of
    /// the first such lane, whatever `fork` returned.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::{engine::{Device, Engine}, op::Error};
    /// struct Host;
    /// impl Device for Host {}
    /// let mut engine = Engine::new(Host);
    /// let split = engine.split(2, |_: &mut Host, lanes| {
    ///     std::thread::scope(|scope| {
    ///         for lane in lanes {
    ///             scope.spawn(move || lane.run(Host, |engine| engine.usage()));
    ///         }
    ///     });
    ///     Ok(())
    /// });
    /// assert!(split.is_ok());
    /// # Ok::<(), Error>(())
    /// ```
    ///
    /// The scratch of a lane may move to another thread, so its elements are
    /// `Send`:
    ///
    /// ```compile_fail,E0277
    /// use tenferro_core::engine::Execution;
    /// fn shared(e: &mut Execution<'_>, cell: &'static std::cell::Cell<u32>) {
    ///     let _ = e.scratch(1, cell);
    /// }
    /// ```
    pub fn split<D: Device, R>(
        &mut self,
        lanes: usize,
        fork: impl FnOnce(&mut D, &mut [Lane]) -> Result<R, Error>,
    ) -> Result<R, Error> {
        self.check_usable()?;
        // A device part that is bound to a domain is never lent here, because
        // its unsafe code relies on staying in its place (K3a).
        if !self.target().is_host() {
            return Err(Error::Unsupported);
        }
        let parts = self.lane_parts();
        let device = parts.device.downcast_mut::<D>().ok_or(Error::Unsupported)?;
        let kept = &mut parts.scratch.lanes;
        if kept.len() < lanes {
            kept.resize_with(lanes, Scratch::default);
        }
        let mut split: Vec<Lane> = kept[..lanes]
            .iter_mut()
            .map(|scratch| Lane {
                scratch: mem::take(scratch),
                pool: parts.pool.clone(),
                plans: parts.plans.cache.clone(),
                lease_limit: parts.leases.limit(),
                usage: Usage::default(),
                broken: None,
            })
            .collect();
        let result = catch_unwind(AssertUnwindSafe(|| fork(device, &mut split)));
        let mut broken = None;
        for (lane, kept) in split.into_iter().zip(kept) {
            *kept = lane.scratch;
            *parts.usage = parts.usage.and(lane.usage);
            broken = broken.or(lane.broken);
        }
        let result = result.unwrap_or_else(|panic| {
            let cause = panic_cause(panic);
            Err(Error::EngineBroken(broken.get_or_insert(cause).clone()))
        });
        match broken {
            Some(cause) => Err(self.break_with(cause)),
            None => result,
        }
    }
}
