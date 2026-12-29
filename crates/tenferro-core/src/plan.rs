//! Bounded caches of numerical plans and of leased vendor plans (E3, E3a).

use std::{
    any::Any,
    cell::UnsafeCell,
    collections::HashMap,
    fmt,
    hash::{BuildHasherDefault, Hash, Hasher},
    ops::{Deref, DerefMut},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex, MutexGuard,
    },
};

/// Multiplicative hash for short internal keys; collisions only cost a scan.
#[derive(Default)]
struct KeyHasher(u64);

impl Hasher for KeyHasher {
    fn finish(&self) -> u64 {
        // The table uses the low bits, the product mixes the high ones.
        self.0 ^ (self.0 >> 32)
    }

    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.write_u64(u64::from(byte));
        }
    }

    fn write_u8(&mut self, value: u8) {
        self.write_u64(u64::from(value));
    }

    fn write_u32(&mut self, value: u32) {
        self.write_u64(u64::from(value));
    }

    fn write_u64(&mut self, value: u64) {
        self.0 = (self.0.rotate_left(5) ^ value).wrapping_mul(0x517c_c1b7_2722_0a95);
    }

    fn write_usize(&mut self, value: usize) {
        self.write_u64(value as u64);
    }
}

/// Passes an already mixed hash through.
#[derive(Default)]
struct Identity(u64);

impl Hasher for Identity {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, _: &[u8]) {}

    fn write_u64(&mut self, value: u64) {
        self.0 = value;
    }
}

/// A value that identifies a plan. Its type is part of the identity, so each
/// op family uses its own key type and cannot collide with another.
///
/// ```
/// use tenferro_core::engine::PlanKey;
/// fn accepts(_: impl PlanKey) {}
/// accepts((4_usize, true));
/// ```
pub trait PlanKey: Hash + Eq + Send + Sync + 'static {}
impl<K: Hash + Eq + Send + Sync + 'static> PlanKey for K {}

/// Counters of one cache since its creation.
///
/// ```
/// use tenferro_core::engine::{CacheStats, PlanCache};
/// assert_eq!(PlanCache::new(4).stats(), CacheStats::default());
/// ```
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CacheStats {
    /// Entries that lookup can find now.
    pub cached: usize,
    /// Lookups answered from the cache.
    pub hits: u64,
    /// Lookups that had to make a plan.
    pub misses: u64,
    /// Entries removed because the limit was reached.
    pub evictions: u64,
}

struct Entry<V> {
    key: Box<dyn Any + Send + Sync>,
    value: V,
    used: u64,
}

/// Least-recently-used table keyed by any [`PlanKey`].
struct Table<V> {
    entries: HashMap<u64, Vec<Entry<V>>, BuildHasherDefault<Identity>>,
    limit: usize,
    clock: u64,
    stats: CacheStats,
}

impl<V> Table<V> {
    fn new(limit: usize) -> Self {
        Self {
            entries: HashMap::default(),
            limit,
            clock: 0,
            stats: CacheStats::default(),
        }
    }

    fn hash<K: PlanKey>(key: &K) -> u64 {
        let mut hasher = KeyHasher::default();
        key.hash(&mut hasher);
        hasher.finish()
    }

    /// The first value of `key` for which `pick` returns something.
    fn find<K: PlanKey, R>(
        &mut self,
        hash: u64,
        key: &K,
        mut pick: impl FnMut(&V) -> Option<R>,
    ) -> Option<R> {
        self.clock += 1;
        for entry in self.entries.get_mut(&hash).into_iter().flatten() {
            if entry.key.downcast_ref::<K>() == Some(key) {
                if let Some(found) = pick(&entry.value) {
                    entry.used = self.clock;
                    self.stats.hits += 1;
                    return Some(found);
                }
            }
        }
        self.stats.misses += 1;
        None
    }

    /// Adds an entry and returns the evicted values, for the caller to drop.
    #[must_use = "drop evicted values after releasing the cache lock"]
    fn insert<K: PlanKey>(&mut self, hash: u64, key: K, value: V) -> Vec<V> {
        let evicted = self.shrink_to(self.limit.saturating_sub(1));
        if self.limit > 0 {
            self.stats.cached += 1;
            self.entries.entry(hash).or_default().push(Entry {
                key: Box::new(key),
                value,
                used: self.clock,
            });
        }
        evicted
    }

    fn shrink_to(&mut self, limit: usize) -> Vec<V> {
        let mut evicted = Vec::new();
        while self.stats.cached > limit {
            let oldest = self
                .entries
                .iter()
                .flat_map(|(&hash, bucket)| {
                    bucket
                        .iter()
                        .enumerate()
                        .map(move |(i, e)| (e.used, hash, i))
                })
                .min();
            let Some((_, hash, index)) = oldest else {
                break;
            };
            if let Some(bucket) = self.entries.get_mut(&hash) {
                evicted.push(bucket.swap_remove(index).value);
                if bucket.is_empty() {
                    self.entries.remove(&hash);
                }
            }
            self.stats.cached -= 1;
            self.stats.evictions += 1;
        }
        evicted
    }

    fn take_all(&mut self) -> impl Sized {
        self.stats.cached = 0;
        std::mem::take(&mut self.entries)
    }
}

type Plans = Table<Arc<dyn Any + Send + Sync>>;

/// A bounded cache of immutable plans that several engines can share.
///
/// ```
/// use tenferro_core::engine::{Device, Engine, PlanCache};
/// struct Host;
/// impl Device for Host {}
/// let plans = PlanCache::new(8);
/// let _a = Engine::new(Host).with_plan_cache(plans.clone());
/// let _b = Engine::new(Host).with_plan_cache(plans.clone());
/// assert_eq!(plans.stats().cached, 0);
/// ```
#[derive(Clone)]
pub struct PlanCache(Arc<Mutex<Plans>>);

impl PlanCache {
    /// Creates a cache of at most `limit` plans; zero keeps none.
    ///
    /// ```
    /// assert_eq!(tenferro_core::engine::PlanCache::new(2).limit(), 2);
    /// ```
    pub fn new(limit: usize) -> Self {
        Self(Arc::new(Mutex::new(Table::new(limit))))
    }

    fn lock(&self) -> MutexGuard<'_, Plans> {
        // A panic cannot leave the table half updated: no user code runs
        // under the lock except `Hash` and `Eq` of a key, before any change.
        self.0
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// The configured number of plans.
    ///
    /// ```
    /// assert_eq!(tenferro_core::engine::PlanCache::new(3).limit(), 3);
    /// ```
    pub fn limit(&self) -> usize {
        self.lock().limit
    }

    /// Changes the limit and evicts the least recently used plans beyond it.
    ///
    /// ```
    /// let plans = tenferro_core::engine::PlanCache::new(3);
    /// plans.set_limit(1);
    /// assert_eq!(plans.limit(), 1);
    /// ```
    pub fn set_limit(&self, limit: usize) {
        let evicted = {
            let mut table = self.lock();
            table.limit = limit;
            table.shrink_to(limit)
        };
        drop(evicted);
    }

    /// Current counters.
    ///
    /// ```
    /// assert_eq!(tenferro_core::engine::PlanCache::new(3).stats().hits, 0);
    /// ```
    pub fn stats(&self) -> CacheStats {
        self.lock().stats
    }

    /// Forgets every plan. A plan in use lives until its last user drops it.
    ///
    /// ```
    /// tenferro_core::engine::PlanCache::new(3).clear();
    /// ```
    pub fn clear(&self) {
        let plans = self.lock().take_all();
        drop(plans);
    }

    /// Finds or makes a plan. `make` runs without the lock, and so do the
    /// destructors of evicted plans.
    pub(crate) fn get<K: PlanKey, P: Any + Send + Sync, E>(
        &self,
        key: K,
        make: impl FnOnce() -> Result<Arc<P>, E>,
    ) -> Result<Arc<P>, E> {
        let hash = Plans::hash(&key);
        let typed = |plan: &Arc<dyn Any + Send + Sync>| plan.clone().downcast::<P>().ok();
        if let Some(plan) = self.lock().find(hash, &key, typed) {
            return Ok(plan);
        }
        let plan = make()?;
        let evicted = self.lock().insert(hash, key, plan.clone());
        drop(evicted);
        Ok(plan)
    }
}

impl fmt::Debug for PlanCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let table = self.lock();
        f.debug_struct("PlanCache")
            .field("limit", &table.limit)
            .field("stats", &table.stats)
            .finish()
    }
}

struct Leased<P> {
    busy: AtomicBool,
    plan: UnsafeCell<P>,
}

// SAFETY (E3): `plan` is reached only through the one `Lease` that holds
// `busy`, so sharing the cell moves exclusive access between threads.
unsafe impl<P: Send> Sync for Leased<P> {}

impl<P> Leased<P> {
    fn try_lease(self: &Arc<Self>) -> Option<Lease<P>> {
        self.busy
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .ok()
            .map(|_| Lease(self.clone()))
    }
}

/// Exclusive use of one mutable vendor plan with its work area.
///
/// Device work that uses the plan keeps the lease until its completion is
/// proven. Dropping the lease returns the plan to the engine, or destroys it
/// if it was evicted or the engine is gone.
///
/// ```
/// use tenferro_core::engine::{Execution, Lease};
/// use tenferro_core::op::Error;
/// fn bump(e: &mut Execution<'_>) -> Result<(), Error> {
///     let mut lease: Lease<Vec<u8>> = e.lease("work", || Ok(Vec::new()))?;
///     lease.push(1);
///     Ok(())
/// }
/// ```
#[must_use = "dropping a lease returns the plan; keep it until the work that uses it completes"]
pub struct Lease<P>(Arc<Leased<P>>);

impl<P> Deref for Lease<P> {
    type Target = P;

    fn deref(&self) -> &P {
        // SAFETY (E3): this lease holds `busy`.
        unsafe { &*self.0.plan.get() }
    }
}

impl<P> DerefMut for Lease<P> {
    fn deref_mut(&mut self) -> &mut P {
        // SAFETY (E3): this lease holds `busy` and is borrowed mutably.
        unsafe { &mut *self.0.plan.get() }
    }
}

impl<P> Drop for Lease<P> {
    fn drop(&mut self) {
        // Pairs with the acquire in `try_lease`.
        self.0.busy.store(false, Ordering::Release);
    }
}

impl<P: fmt::Debug> fmt::Debug for Lease<P> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("Lease").field(&**self).finish()
    }
}

/// The engine-owned table of leased plans. It needs no lock: only `&mut
/// Engine` reaches it, and a returning lease touches just its own flag.
pub(crate) struct Leases(Table<Arc<dyn Any + Send + Sync>>);

impl Leases {
    pub(crate) fn new(limit: usize) -> Self {
        Self(Table::new(limit))
    }

    pub(crate) fn limit(&self) -> usize {
        self.0.limit
    }

    pub(crate) fn stats(&self) -> CacheStats {
        self.0.stats
    }

    pub(crate) fn lease<K: PlanKey, P: Send + 'static, E>(
        &mut self,
        key: K,
        make: impl FnOnce() -> Result<P, E>,
    ) -> Result<Lease<P>, E> {
        let hash = Plans::hash(&key);
        let idle = |plan: &Arc<dyn Any + Send + Sync>| {
            plan.clone().downcast::<Leased<P>>().ok()?.try_lease()
        };
        if let Some(lease) = self.0.find(hash, &key, idle) {
            return Ok(lease);
        }
        let plan = Arc::new(Leased {
            busy: AtomicBool::new(true),
            plan: UnsafeCell::new(make()?),
        });
        drop(self.0.insert(hash, key, plan.clone()));
        Ok(Lease(plan))
    }
}
