//! Bounded caches of numerical plans and of leased vendor plans (E3, E3a).

use std::{
    any::Any,
    cell::UnsafeCell,
    collections::HashMap,
    fmt,
    hash::{BuildHasherDefault, Hash, Hasher},
    ops::{Deref, DerefMut},
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc, Mutex, MutexGuard,
    },
};

use crate::erased::Shared;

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
/// # Examples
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
/// # Examples
///
/// ```
/// use tenferro_core::engine::{CacheStats, PlanCache};
/// assert_eq!(PlanCache::new(4).stats(), CacheStats::default());
/// ```
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CacheStats {
    /// Entries that lookup can find now.
    pub cached: usize,
    /// Lookups answered from the cache. An engine that asks for the same plan
    /// again and again keeps it at hand and does not look it up.
    pub hits: u64,
    /// Lookups that had to make a plan.
    pub misses: u64,
    /// Entries removed because the limit was reached.
    pub evictions: u64,
}

fn hash_of<K: PlanKey>(key: &K) -> u64 {
    let mut hasher = KeyHasher::default();
    key.hash(&mut hasher);
    hasher.finish()
}

struct Entry<V> {
    key: Shared,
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

    /// The first value of `key` for which `pick` returns something.
    fn find<K: PlanKey, R>(
        &mut self,
        hash: u64,
        key: &K,
        mut pick: impl FnMut(&Entry<V>) -> Option<R>,
    ) -> Option<R> {
        self.clock += 1;
        for entry in self.entries.get_mut(&hash).into_iter().flatten() {
            if entry.key.downcast_ref::<K>() == Some(key) {
                if let Some(found) = pick(entry) {
                    entry.used = self.clock;
                    self.stats.hits += 1;
                    return Some(found);
                }
            }
        }
        self.stats.misses += 1;
        None
    }

    /// As [`find`](Self::find), but it is not counted as a lookup.
    fn peek<K: PlanKey, R>(
        &self,
        hash: u64,
        key: &K,
        pick: impl FnMut(&Entry<V>) -> Option<R>,
    ) -> Option<R> {
        let bucket = self.entries.get(&hash).into_iter().flatten();
        bucket
            .filter(|entry| entry.key.downcast_ref::<K>() == Some(key))
            .find_map(pick)
    }

    /// Adds an entry and returns the evicted values, for the caller to drop.
    #[must_use = "drop evicted values after releasing the cache lock"]
    fn insert<K: PlanKey>(&mut self, hash: u64, key: K, value: V) -> Vec<V> {
        let evicted = self.shrink_to(self.limit.saturating_sub(1));
        if self.limit > 0 {
            self.stats.cached += 1;
            self.entries.entry(hash).or_default().push(Entry {
                key: Shared::shared(Arc::new(key)),
                value,
                used: self.clock,
            });
        }
        evicted
    }

    /// Marks an entry as just used, if it is still there.
    fn touch(&mut self, hash: u64, key: &Shared) {
        for entry in self.entries.get_mut(&hash).into_iter().flatten() {
            if entry.key.ptr_eq(key) {
                entry.used = self.clock;
            }
        }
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

struct Cache {
    table: Mutex<Table<Shared>>,
    /// Grows whenever a plan is removed.
    generation: AtomicU64,
}

/// A bounded cache of immutable plans that several engines can share.
///
/// # Examples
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
pub struct PlanCache(Arc<Cache>);

impl PlanCache {
    /// Creates a cache of at most `limit` plans; zero keeps none.
    ///
    /// # Examples
    ///
    /// ```
    /// assert_eq!(tenferro_core::engine::PlanCache::new(2).limit(), 2);
    /// ```
    pub fn new(limit: usize) -> Self {
        Self(Arc::new(Cache {
            table: Mutex::new(Table::new(limit)),
            generation: AtomicU64::new(0),
        }))
    }

    fn lock(&self) -> MutexGuard<'_, Table<Shared>> {
        // A panic cannot leave the table half updated: no user code runs
        // under the lock except `Hash` and `Eq` of a key, before any change.
        self.0
            .table
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Ends every engine's private use of a removed plan.
    fn removed(&self) {
        self.0.generation.fetch_add(1, Ordering::Release);
    }

    /// The configured number of plans.
    ///
    /// # Examples
    ///
    /// ```
    /// assert_eq!(tenferro_core::engine::PlanCache::new(3).limit(), 3);
    /// ```
    pub fn limit(&self) -> usize {
        self.lock().limit
    }

    /// Changes the limit and evicts the least recently used plans beyond it.
    ///
    /// # Examples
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
        self.removed();
        drop(evicted);
    }

    /// Current counters.
    ///
    /// # Examples
    ///
    /// ```
    /// assert_eq!(tenferro_core::engine::PlanCache::new(3).stats().hits, 0);
    /// ```
    pub fn stats(&self) -> CacheStats {
        self.lock().stats
    }

    /// Forgets every plan. A plan in use lives until its last user drops it.
    ///
    /// # Examples
    ///
    /// ```
    /// tenferro_core::engine::PlanCache::new(3).clear();
    /// ```
    pub fn clear(&self) {
        let plans = self.lock().take_all();
        self.removed();
        drop(plans);
    }
}

/// An engine's access to its [`PlanCache`].
pub(crate) struct Plans {
    pub(crate) cache: PlanCache,
    /// Hash of the last lookup.
    last: u64,
    /// The plan of the last two lookups, found again without the lock.
    recent: Option<Recent>,
}

struct Recent {
    generation: u64,
    hash: u64,
    key: Shared,
    plan: Shared,
}

impl Plans {
    pub(crate) fn new(cache: PlanCache) -> Self {
        Self {
            cache,
            last: 0,
            recent: None,
        }
    }

    /// Drops the plan kept at hand.
    pub(crate) fn forget(&mut self) {
        self.recent = None;
    }

    /// Finds or makes a plan. `make` runs without the lock, and so do the
    /// destructors of evicted plans.
    ///
    /// # Errors
    /// Returns the error of `make`, such as [`Error::Unsupported`](crate::op::Error::Unsupported),
    /// when the plan is not cached.
    #[inline]
    pub(crate) fn get<K: PlanKey, P: Any + Send + Sync, E>(
        &mut self,
        key: K,
        make: impl FnOnce() -> Result<Arc<P>, E>,
    ) -> Result<Arc<P>, E> {
        if self.holds::<K, P>(&key) {
            let recent = self.recent.as_ref();
            if let Some(plan) = recent.and_then(|recent| recent.plan.downcast()) {
                return Ok(plan);
            }
        }
        self.look_up(key, make)
    }

    /// As [`get`](Self::get), but a plan at hand is lent and not counted: it
    /// stays in `recent` while `self` is borrowed.
    #[inline]
    pub(crate) fn lend<K: PlanKey, P: Any + Send + Sync, E>(
        &mut self,
        key: K,
        make: impl FnOnce() -> Result<Arc<P>, E>,
    ) -> Result<PlanRef<'_, P>, E> {
        if !self.holds::<K, P>(&key) {
            return self.look_up(key, make).map(|plan| PlanRef(Held::Own(plan)));
        }
        let recent = self.recent.as_ref();
        match recent.and_then(|recent| recent.plan.downcast_ref()) {
            Some(plan) => Ok(PlanRef(Held::Lent(plan))),
            None => unreachable!("`holds` found this plan"),
        }
    }

    /// Whether the plan at hand is the one for `key` and still cached.
    #[inline]
    fn holds<K: PlanKey, P: Any>(&self, key: &K) -> bool {
        self.recent.as_ref().is_some_and(|recent| {
            recent.key.downcast_ref::<K>() == Some(key)
                && recent.generation == self.cache.0.generation.load(Ordering::Acquire)
                && recent.plan.is::<P>()
        })
    }

    /// The locked part of [`Self::get`].
    ///
    /// # Errors
    /// Returns the error of `make`, such as [`Error::Unsupported`](crate::op::Error::Unsupported),
    /// when the plan is not cached.
    fn look_up<K: PlanKey, P: Any + Send + Sync, E>(
        &mut self,
        key: K,
        make: impl FnOnce() -> Result<Arc<P>, E>,
    ) -> Result<Arc<P>, E> {
        let hash = hash_of(&key);
        let generation = self.cache.0.generation.load(Ordering::Acquire);
        let previous = self.recent.take();
        let repeated = std::mem::replace(&mut self.last, hash) == hash;
        let found = {
            let mut table = self.cache.lock();
            if let Some(previous) = &previous {
                table.touch(previous.hash, &previous.key);
            }
            table.find(hash, &key, |entry| {
                let plan = entry.value.downcast::<P>()?;
                Some((plan, repeated.then(|| entry.key.clone())))
            })
        };
        drop(previous);
        if let Some((plan, key)) = found {
            self.recent = key.map(|key| Recent {
                generation,
                hash,
                key,
                plan: Shared::shared(plan.clone()),
            });
            return Ok(plan);
        }
        let plan = make()?;
        let evicted = {
            let mut table = self.cache.lock();
            // Another engine, such as another lane, may have made the same plan
            // meanwhile. The first one stays, so that a key has one plan.
            if let Some(first) = table.peek(hash, &key, |entry| entry.value.downcast::<P>()) {
                return Ok(first);
            }
            table.insert(hash, key, Shared::shared(plan.clone()))
        };
        if !evicted.is_empty() {
            self.cache.removed();
        }
        Ok(plan)
    }
}

/// An immutable plan that a kernel uses during its call; see
/// [`Execution::plan_with_workspace`](crate::engine::Execution::plan_with_workspace).
///
/// # Examples
///
/// ```
/// use tenferro_core::engine::PlanRef;
/// fn length(plan: &PlanRef<'_, Vec<f64>>) -> usize { plan.len() }
/// ```
pub struct PlanRef<'a, P>(Held<'a, P>);

enum Held<'a, P> {
    /// The engine keeps the plan alive.
    Lent(&'a P),
    Own(Arc<P>),
}

impl<P> Deref for PlanRef<'_, P> {
    type Target = P;

    #[inline]
    fn deref(&self) -> &P {
        match &self.0 {
            Held::Lent(plan) => plan,
            Held::Own(plan) => plan,
        }
    }
}

impl<P: fmt::Debug> fmt::Debug for PlanRef<'_, P> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("PlanRef").field(&**self).finish()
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
/// # Examples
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
pub(crate) struct Leases(Table<Shared>);

impl Leases {
    pub(crate) fn new(limit: usize) -> Self {
        Self(Table::new(limit))
    }

    pub(crate) fn limit(&self) -> usize {
        self.0.limit
    }

    /// Forgets every plan. A plan in use lives until its lease ends.
    pub(crate) fn clear(&mut self) {
        drop(self.0.take_all());
    }

    pub(crate) fn stats(&self) -> CacheStats {
        self.0.stats
    }

    pub(crate) fn lease<K: PlanKey, P: Send + 'static, E>(
        &mut self,
        key: K,
        make: impl FnOnce() -> Result<P, E>,
    ) -> Result<Lease<P>, E> {
        let hash = hash_of(&key);
        let idle = |entry: &Entry<Shared>| {
            let plan = entry.value.downcast::<Leased<P>>()?;
            plan.try_lease()
        };
        if let Some(lease) = self.0.find(hash, &key, idle) {
            return Ok(lease);
        }
        let plan = Arc::new(Leased {
            busy: AtomicBool::new(true),
            plan: UnsafeCell::new(make()?),
        });
        drop(self.0.insert(hash, key, Shared::shared(plan.clone())));
        Ok(Lease(plan))
    }
}
