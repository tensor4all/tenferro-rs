//! Caller-owned execution resources.

use crate::{
    op::Error,
    storage::HostPool,
    target::{SubmissionToken, Target},
};
use std::{
    any::{Any, TypeId},
    collections::HashMap,
    hash::{BuildHasherDefault, Hasher},
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    },
};

#[derive(Default)]
struct FastHasher(u64);

impl Hasher for FastHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        let mut hash = self.0;
        for &byte in bytes {
            hash = (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3);
        }
        self.0 = hash;
    }

    fn write_u64(&mut self, value: u64) {
        self.0 = (self.0 ^ value).wrapping_mul(0x517c_c1b7_2722_0a95);
    }

    fn write_usize(&mut self, value: usize) {
        self.write_u64(value as u64);
    }

    fn write_u8(&mut self, value: u8) {
        self.0 = (self.0 ^ u64::from(value)).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
}

type FastMap<K, V> = HashMap<K, V, BuildHasherDefault<FastHasher>>;

static NEXT_DOMAIN: AtomicU64 = AtomicU64::new(1);

/// Where an engine executes.
///
/// ```
/// use tenferro_core::engine::Placement;
/// assert_eq!(Placement::Host, Placement::Host);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Placement {
    /// Host memory executed on the calling thread or a CPU pool.
    Host,
    /// Device memory ordered on a stream.
    Device,
}

/// Placement and capability requirements without a live engine (E1).
///
/// ```
/// use tenferro_core::engine::{EngineTarget, Placement};
/// let target = EngineTarget::new(Placement::Host);
/// assert!(target.is_host());
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EngineTarget {
    placement: Placement,
}

impl EngineTarget {
    /// Creates a target description for one placement.
    ///
    /// ```
    /// let target = tenferro_core::engine::EngineTarget::new(tenferro_core::engine::Placement::Device);
    /// assert!(!target.is_host());
    /// ```
    pub const fn new(placement: Placement) -> Self {
        Self { placement }
    }

    /// Returns the required placement.
    ///
    /// ```
    /// let target = tenferro_core::engine::EngineTarget::new(tenferro_core::engine::Placement::Host);
    /// assert_eq!(target.placement(), tenferro_core::engine::Placement::Host);
    /// ```
    pub const fn placement(self) -> Placement {
        self.placement
    }

    /// Returns whether this target is host memory.
    ///
    /// ```
    /// assert!(tenferro_core::engine::EngineTarget::new(tenferro_core::engine::Placement::Host).is_host());
    /// ```
    pub const fn is_host(self) -> bool {
        matches!(self.placement, Placement::Host)
    }
}

/// A backend resource exposed through checked type access.
///
/// ```
/// use tenferro_core::engine::{Device, Placement};
/// struct Host;
/// impl Device for Host {}
/// let host = Host;
/// assert_eq!(host.placement(), Placement::Host);
/// ```
pub trait Device: Any {
    /// Declares the placement served by this backend resource.
    ///
    /// ```
    /// use tenferro_core::engine::{Device, Placement};
    /// struct Host;
    /// impl Device for Host {}
    /// assert_eq!(Host.placement(), Placement::Host);
    /// ```
    fn placement(&self) -> Placement {
        Placement::Host
    }
}

/// Execution authority and its local resource caches.
///
/// ```
/// use tenferro_core::engine::{Device, Engine};
/// struct Host;
/// impl Device for Host {}
/// let mut engine = Engine::new(Host);
/// engine.recover();
/// ```
pub struct Engine {
    device: Box<dyn Device>,
    domain: u64,
    submission: u64,
    pub(crate) pool: HostPool,
    pub(crate) broken: Option<String>,
    plans: FastMap<(TypeId, usize, bool), Arc<dyn Any + Send + Sync>>,
    scratch: Vec<(TypeId, Box<dyn Any>)>,
}

/// A scoped execution borrow; it cannot replace the validated engine.
///
/// ```
/// use tenferro_core::engine::Execution;
/// fn uses_execution(_: Execution<'_>) {}
/// ```
pub struct Execution<'a>(pub(crate) &'a mut Engine);

impl Engine {
    /// Creates an engine with backend-owned resources.
    ///
    /// ```
    /// use tenferro_core::engine::{Device, Engine};
    /// struct Host;
    /// impl Device for Host {}
    /// let _ = Engine::new(Host);
    /// ```
    pub fn new(device: impl Device) -> Self {
        Self {
            device: Box::new(device),
            domain: NEXT_DOMAIN.fetch_add(1, Ordering::Relaxed),
            submission: 0,
            pool: HostPool::new(1 << 20),
            broken: None,
            plans: FastMap::default(),
            scratch: Vec::new(),
        }
    }

    /// Replaces the engine's host block pool.
    ///
    /// # Examples
    /// ```
    /// use tenferro_core::{
    ///     engine::{Device, Engine},
    ///     storage::HostPool,
    /// };
    /// struct Host;
    /// impl Device for Host {}
    /// let engine = Engine::new(Host).with_host_pool(HostPool::new(4096));
    /// assert_eq!(engine.engine_target().placement(), tenferro_core::engine::Placement::Host);
    /// ```
    pub fn with_host_pool(mut self, pool: HostPool) -> Self {
        self.pool = pool;
        self
    }

    /// Describes this engine's placement for support decisions.
    ///
    /// ```
    /// use tenferro_core::engine::{Device, Engine, Placement};
    /// struct Host;
    /// impl Device for Host {}
    /// let engine = Engine::new(Host);
    /// assert_eq!(engine.engine_target().placement(), Placement::Host);
    /// ```
    pub fn engine_target(&self) -> EngineTarget {
        EngineTarget::new(self.device.placement())
    }

    /// Resets local CPU execution state after a kernel panic.
    ///
    /// ```
    /// use tenferro_core::engine::{Device, Engine};
    /// struct Host;
    /// impl Device for Host {}
    /// Engine::new(Host).recover();
    /// ```
    pub fn recover(&mut self) {
        self.pool = HostPool::new(1 << 20);
        self.plans.clear();
        self.scratch.clear();
        self.broken = None;
    }
}

impl Execution<'_> {
    /// Checks the backend's concrete resource type.
    ///
    /// ```
    /// use tenferro_core::engine::{Device, Execution};
    /// struct Host;
    /// impl Device for Host {}
    /// fn is_host(e: &Execution<'_>) -> bool { e.device::<Host>().is_some() }
    /// ```
    pub fn device<D: Device>(&self) -> Option<&D> {
        (&*self.0.device as &dyn Any).downcast_ref()
    }

    /// Creates a submission token for a device target and begins a new target
    /// generation (K2).
    ///
    /// # Errors
    /// Returns [`Error::EngineBroken`] when the engine must be recovered.
    ///
    /// ```
    /// use tenferro_core::{engine::Execution, target::Target};
    /// fn token(e: &mut Execution<'_>, t: &mut Target<'_>)
    ///     -> Result<tenferro_core::target::SubmissionToken, tenferro_core::op::Error> {
    ///     e.submission_token(t)
    /// }
    /// ```
    pub fn submission_token(&mut self, target: &mut Target<'_>) -> Result<SubmissionToken, Error> {
        if let Some(cause) = &self.0.broken {
            return Err(Error::EngineBroken(cause.clone()));
        }
        self.0.submission = self.0.submission.wrapping_add(1).max(1);
        Ok(target.prepare_submission(self.0.domain, self.0.submission))
    }

    /// Looks up an immutable transform plan by type, length and direction.
    ///
    /// ```
    /// use tenferro_core::engine::Execution;
    /// use std::sync::Arc;
    /// fn plan(e: &mut Execution<'_>) { assert_eq!(*e.plan(4, false, || Arc::new(4)), 4); }
    /// ```
    ///
    /// # Panics
    /// Panics if a cached plan for the same type and key cannot be downcast,
    /// or if the cache eviction key is missing while the cache is full (both
    /// internal invariant violations).
    pub fn plan<P: Any + Send + Sync>(
        &mut self,
        len: usize,
        inverse: bool,
        make: impl FnOnce() -> Arc<P>,
    ) -> Arc<P> {
        let key = (TypeId::of::<P>(), len, inverse);
        if let Some(plan) = self.0.plans.get(&key) {
            return plan
                .clone()
                .downcast()
                .expect("plan type is part of the key");
        }
        let plan = make();
        if self.0.plans.len() == 16 {
            let oldest = *self.0.plans.keys().next().unwrap();
            self.0.plans.remove(&oldest);
        }
        self.0.plans.insert(key, plan.clone());
        plan
    }

    /// Borrows reusable initialized scratch of a given element type.
    ///
    /// ```
    /// use tenferro_core::engine::Execution;
    /// fn scratch(e: &mut Execution<'_>) { assert_eq!(e.scratch(2, 0_u32).len(), 2); }
    /// ```
    ///
    /// # Panics
    /// Panics if the cached scratch entry for `T` cannot be downcast to
    /// `Vec<T>` (an internal invariant violation).
    pub fn scratch<T: Copy + 'static>(&mut self, len: usize, value: T) -> &mut [T] {
        let key = TypeId::of::<T>();
        let position = self
            .0
            .scratch
            .iter()
            .position(|(entry_type, _)| *entry_type == key);
        let index = match position {
            Some(index) => index,
            None => {
                self.0.scratch.push((key, Box::new(Vec::<T>::new())));
                self.0.scratch.len() - 1
            }
        };
        let buf = self.0.scratch[index]
            .1
            .downcast_mut::<Vec<T>>()
            .expect("scratch type is part of the key");
        if buf.len() < len {
            buf.resize(len, value);
        }
        &mut buf[..len]
    }
}
