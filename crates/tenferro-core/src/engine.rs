//! Caller-owned execution resources.

use crate::storage::HostPool;
use std::{
    any::{Any, TypeId},
    collections::HashMap,
    sync::Arc,
};

/// A backend resource exposed through checked type access.
///
/// ```
/// use tenferro_core::engine::Device;
/// struct Host;
/// impl Device for Host {}
/// ```
pub trait Device: Any {}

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
    pub(crate) pool: HostPool,
    pub(crate) broken: Option<String>,
    plans: HashMap<(TypeId, usize, bool), Arc<dyn Any + Send + Sync>>,
    scratch: HashMap<TypeId, Box<dyn Any>>,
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
            pool: HostPool::new(1 << 20),
            broken: None,
            plans: HashMap::new(),
            scratch: HashMap::new(),
        }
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

    /// Looks up an immutable transform plan by type, length and direction.
    ///
    /// ```
    /// use tenferro_core::engine::Execution;
    /// use std::sync::Arc;
    /// fn plan(e: &mut Execution<'_>) { assert_eq!(*e.plan(4, false, || Arc::new(4)), 4); }
    /// ```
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
    pub fn scratch<T: Copy + 'static>(&mut self, len: usize, value: T) -> &mut [T] {
        let buf = self
            .0
            .scratch
            .entry(TypeId::of::<T>())
            .or_insert_with(|| Box::new(Vec::<T>::new()));
        let buf = buf
            .downcast_mut::<Vec<T>>()
            .expect("scratch type is part of the key");
        if buf.len() < len {
            buf.resize(len, value);
        }
        &mut buf[..len]
    }
}
