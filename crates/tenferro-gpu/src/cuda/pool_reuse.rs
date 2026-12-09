//! What the device pool does when an allocation cannot reuse its idle memory (#2998).
//!
//! Every device allocation this crate makes from the runtime's memory pool goes through
//! [`allocate`]. The pool is the driver's stream-ordered `CUmemoryPool`: it serves a request
//! from an idle reserved block that holds it, and otherwise maps new device memory. It reports
//! reserved and used bytes but no block sizes, and it never merges two idle blocks.
//!
//! **Best-fit reuse of the cuTENSOR workspace ([`IdleCache`]).** On the owner's A100 traces
//! (#3010, #3016) the contractions ask for 8 GiB operands and an 8 GiB + 64 MiB cuTENSOR
//! workspace. In the driver's pool the two compete for the same blocks: an 8 GiB request can
//! take the larger block, and the next workspace then fits none of the idle 8 GiB blocks, so
//! the pool maps a new one beside 9.4 GB it cannot use. #3016's first head trimmed the idle
//! memory back after every such *reuse miss*; on the A100 every run then missed about four
//! times and paid a synchronization, a trim and a regrow of 7.5–8.7 GB each, which made the
//! steady run 25 % slower. The workspace is the one allocation whose whole life this crate
//! owns (borrowed for one call, handed back when the call is enqueued) and that accepts any
//! block at least as large as asked, so it no longer goes back to the driver: a returned
//! workspace block stays in the runtime's [`IdleCache`], and the next workspace takes the
//! smallest cached block that holds it (best fit). A block is not split; it serves a request
//! only when the request is more than half of it, so a large block never stands in for a
//! small request. A request no cached block serves first hands the cached blocks smaller than
//! itself back to the driver (they could not serve it, and the new block will serve anything
//! they could from half its size up), then allocates from the pool.
//!
//! **The cache is bounded, and gives way before the pool grows.** On the A100 at `03780193e`
//! (#3016, primerose job 10666) the unbounded cache held 11.5 GB after the run, counted by the
//! driver as used, and pool `reserved` peaked at 39.4 GB, against 27.0 GB at `2f3526620`
//! before the cache: tensors grew the pool beside cached blocks they were not allowed to use.
//! Two rules bound it:
//!
//! - *Factor two*, as above: a cached block serves only a request of more than half its size.
//! - *A byte cap* ([`IdleCache::with_cap`], `TENFERRO_CUDA_WORKSPACE_CACHE_MIB`, default an eighth
//!   of the device's memory: about 10.6 GB on an 80 GB A100, enough for the 8 GiB + 64 MiB
//!   workspace and less than the 11.5 GB measured). A returned block beyond the cap goes
//!   back to the driver, oldest first; a block larger than the cap is never cached.
//!
//! Before any pooled allocation whose request is larger than the pool's idle bytes, so that the
//! pool must map new memory, [`allocate`] hands back the cached block that would serve a
//! workspace of that size ([`Release::Serving`], same factor-two rule): its free is
//! stream-ordered on the runtime's one stream, so the request reuses it and `reserved` does not
//! grow. The factor-two rule keeps a small tensor from taking a large workspace block, which
//! would only move the growth to the next workspace. A request the pool's idle bytes cover
//! hands nothing back, so the steady state, where the pool no longer grows, keeps every
//! cached block and the reuse misses stay where the cache put them.
//!
//! **A reuse miss is reported, not trimmed.** A *reuse miss* is a request that grew the pool
//! although the pool's idle bytes before it were at least the request. With the trace on it
//! prints one line with the request size and the idle blocks: the workspace blocks in the
//! cache (exact), and the driver's idle blocks as modelled by [`IdleModel`] (the driver
//! reports none, so the model replays the sizes this crate allocated and freed).
//!
//! **An allocation that fails is retried once after a trim.** This is the shape of PyTorch's
//! `cudaMallocAsync` backend (`c10/cuda/CUDAMallocAsyncAllocator.cpp`, `mallocAsync`): on
//! `CUDA_ERROR_OUT_OF_MEMORY` hand the cached workspace blocks back, synchronize the stream,
//! `cuMemPoolTrimTo(0)`, and retry exactly once. This is the only trim this module makes. The
//! retention budget the pool keeps idle is then a ceiling that gives way under pressure
//! instead of turning a fitting request into an out-of-memory error.
//!
//! Both events are counted on the runtime ([`Counters`]) and, with `TENFERRO_CUDA_POOL_TRACE`
//! on, each prints one line ([`trace_line`]).

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};

/// The pool operations [`allocate`] needs, so a test drives it without a device.
pub(crate) trait Pool {
    /// The pool's reserved and used bytes (`RESERVED_MEM_CURRENT`, `USED_MEM_CURRENT`).
    fn pool_bytes(&self) -> (u64, u64);
    /// Wait for the stream, so every stream-ordered free has completed.
    fn synchronize(&mut self) -> t4a_cuda_runtime::Result<()>;
    /// Return idle pool memory to the driver until fewer than `keep_bytes` stay reserved.
    fn trim_to(&mut self, keep_bytes: usize) -> t4a_cuda_runtime::Result<()>;
}

impl Pool for t4a_cuda_runtime::Runtime {
    fn pool_bytes(&self) -> (u64, u64) {
        let stats = self.stats();
        (stats.pool_reserved_bytes, stats.pool_used_bytes)
    }

    fn synchronize(&mut self) -> t4a_cuda_runtime::Result<()> {
        t4a_cuda_runtime::Runtime::synchronize(self)
    }

    fn trim_to(&mut self, keep_bytes: usize) -> t4a_cuda_runtime::Result<()> {
        self.trim_pool(keep_bytes)
    }
}

/// How many distinct block sizes a [`Histogram`] lists one by one, largest first; the rest are
/// summed into one count and one byte total.
pub(crate) const HISTOGRAM_SIZES: usize = 8;

/// Idle block sizes at one moment: the largest [`HISTOGRAM_SIZES`] distinct sizes with their
/// counts, and the count and bytes of every smaller block.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct Histogram {
    /// `(block bytes, blocks of that size)`, largest size first.
    pub(crate) sizes: Vec<(u64, u64)>,
    /// Blocks smaller than every listed size.
    pub(crate) other_blocks: u64,
    /// Their bytes.
    pub(crate) other_bytes: u64,
}

impl Histogram {
    fn of<'a>(blocks: impl DoubleEndedIterator<Item = (u64, &'a u64)>) -> Histogram {
        let mut histogram = Histogram::default();
        for (bytes, &count) in blocks.rev() {
            if count == 0 {
                continue;
            }
            if histogram.sizes.len() < HISTOGRAM_SIZES {
                histogram.sizes.push((bytes, count));
            } else {
                histogram.other_blocks += count;
                histogram.other_bytes += bytes * count;
            }
        }
        histogram
    }

    /// `<bytes>x<count>,…` (`-` when empty), then the other blocks.
    fn render(&self) -> String {
        let sizes = if self.sizes.is_empty() {
            "-".to_owned()
        } else {
            self.sizes
                .iter()
                .map(|(bytes, count)| format!("{bytes}x{count}"))
                .collect::<Vec<_>>()
                .join(",")
        };
        format!(
            "{sizes} other_blocks {} other_bytes {}",
            self.other_blocks, self.other_bytes
        )
    }
}

/// The driver pool's idle blocks as this crate can reconstruct them, for the trace only.
///
/// The driver reports no block sizes, so the model replays what this crate saw: a freed
/// allocation adds an idle block of its size; a request served without growing the pool takes
/// the smallest modelled block that holds it and leaves the remainder idle (the driver
/// sub-allocates); a request that grew the pool leaves the part of the growth it did not use
/// idle; a trim that leaves the pool with no idle bytes empties the model. It is exact for
/// blocks this large when every allocation goes through [`allocate`] and frees are recorded;
/// raw-scope scratch and cross-runtime copies are not seen, the driver may coalesce small
/// neighbouring frees, and its release threshold can release blocks the model still lists.
#[derive(Debug, Default)]
pub(crate) struct IdleModel {
    blocks: BTreeMap<u64, u64>,
}

impl IdleModel {
    /// A block of `bytes` became idle.
    pub(crate) fn freed(&mut self, bytes: u64) {
        if bytes > 0 {
            *self.blocks.entry(bytes).or_insert(0) += 1;
        }
    }

    fn remove(&mut self, bytes: u64) {
        if let Some(count) = self.blocks.get_mut(&bytes) {
            *count -= 1;
            if *count == 0 {
                self.blocks.remove(&bytes);
            }
        }
    }

    /// A request of `bytes` was served, and grew the pool by `grown_bytes`.
    pub(crate) fn served(&mut self, bytes: u64, grown_bytes: u64) {
        if grown_bytes > 0 {
            self.freed(grown_bytes.saturating_sub(bytes));
            return;
        }
        let fit = self.blocks.range(bytes..).next().map(|(&size, _)| size);
        if let Some(size) = fit {
            self.remove(size);
            self.freed(size - bytes);
        }
    }

    /// Forget every block: the pool was trimmed to its used bytes.
    pub(crate) fn clear(&mut self) {
        self.blocks.clear();
    }

    /// The modelled idle blocks.
    pub(crate) fn histogram(&self) -> Histogram {
        Histogram::of(self.blocks.iter().map(|(&size, count)| (size, count)))
    }
}

/// Idle blocks this crate keeps out of the driver's pool and reuses best fit (the cuTENSOR
/// workspace, see the module documentation), never more bytes than its cap
/// ([`Self::with_cap`]).
#[derive(Debug)]
pub(crate) struct IdleCache<B> {
    /// Blocks by size; each with the sequence number of its [`Self::put`], oldest first.
    blocks: BTreeMap<u64, Vec<(u64, B)>>,
    bytes: u64,
    cap: u64,
    next_put: u64,
}

impl<B> Default for IdleCache<B> {
    /// A cache with no byte cap.
    fn default() -> Self {
        IdleCache::with_cap(u64::MAX)
    }
}

impl<B> IdleCache<B> {
    /// A cache that never holds more than `cap` bytes.
    pub(crate) fn with_cap(cap: u64) -> Self {
        IdleCache {
            blocks: BTreeMap::new(),
            bytes: 0,
            cap,
            next_put: 0,
        }
    }

    /// Bytes the cached blocks hold.
    pub(crate) fn bytes(&self) -> u64 {
        self.bytes
    }

    /// The smallest cached block that holds `bytes` and of which `bytes` is more than half,
    /// with its length; among blocks of one size, the one put last.
    pub(crate) fn take(&mut self, bytes: u64) -> Option<(u64, B)> {
        let ceiling = bytes.saturating_mul(2).saturating_sub(1);
        let size = *self.blocks.range(bytes..=ceiling).next()?.0;
        let list = self.blocks.get_mut(&size)?;
        let (_, block) = list.pop()?;
        if list.is_empty() {
            self.blocks.remove(&size);
        }
        self.bytes -= size;
        Some((size, block))
    }

    /// Keep `block` of `bytes` for a later [`Self::take`], within the cap: a block larger than
    /// the cap is not kept, and otherwise the blocks put longest ago are removed until the
    /// cache fits the cap again. Returns the blocks not kept, with their lengths, for the
    /// caller to drop outside the cache's lock.
    pub(crate) fn put(&mut self, bytes: u64, block: B) -> Vec<(u64, B)> {
        if bytes > self.cap {
            return vec![(bytes, block)];
        }
        let order = self.next_put;
        self.next_put += 1;
        self.blocks.entry(bytes).or_default().push((order, block));
        self.bytes += bytes;
        let mut removed = Vec::new();
        while self.bytes > self.cap {
            // The block just put is the newest and fits the cap alone, so another is older.
            let Some(size) = self
                .blocks
                .iter()
                .filter_map(|(&size, list)| list.first().map(|&(order, _)| (order, size)))
                .min()
                .map(|(_, size)| size)
            else {
                break;
            };
            let Some(list) = self.blocks.get_mut(&size) else {
                break;
            };
            let (_, oldest) = list.remove(0);
            if list.is_empty() {
                self.blocks.remove(&size);
            }
            self.bytes -= size;
            removed.push((size, oldest));
        }
        removed
    }

    /// Remove the blocks smaller than `bytes`, with their lengths, for the caller to drop
    /// outside the cache's lock.
    pub(crate) fn evict_below(&mut self, bytes: u64) -> Vec<(u64, B)> {
        let kept = self.blocks.split_off(&bytes);
        let evicted = std::mem::replace(&mut self.blocks, kept);
        let evicted: Vec<(u64, B)> = evicted
            .into_iter()
            .flat_map(|(size, list)| list.into_iter().map(move |(_, block)| (size, block)))
            .collect();
        self.bytes -= evicted.iter().map(|(size, _)| size).sum::<u64>();
        evicted
    }

    /// Remove every block, for the caller to drop outside the cache's lock.
    pub(crate) fn drain(&mut self) -> Vec<(u64, B)> {
        self.bytes = 0;
        std::mem::take(&mut self.blocks)
            .into_iter()
            .flat_map(|(size, list)| list.into_iter().map(move |(_, block)| (size, block)))
            .collect()
    }

    /// The cached blocks.
    pub(crate) fn histogram(&self) -> Histogram {
        let counts: BTreeMap<u64, u64> = self
            .blocks
            .iter()
            .map(|(&size, list)| (size, list.len() as u64))
            .collect();
        Histogram::of(counts.iter().map(|(&size, count)| (size, count)))
    }
}

/// One event of [`allocate`] that the trace reports.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Event {
    /// The first attempt ran out of memory; the cached blocks were handed back, the pool was
    /// synchronized, trimmed to zero and asked once more.
    Retry {
        /// The request.
        bytes: u64,
        /// Retries made for this request: always 1.
        retries: u64,
        /// Reserved bytes the trim returned to the driver.
        trimmed_bytes: u64,
        /// Whether the retry got the memory.
        succeeded: bool,
    },
    /// The request grew the pool although its idle bytes covered it.
    ReuseMiss {
        /// The request.
        request_bytes: u64,
        /// The pool's idle bytes (reserved minus used) before the request.
        idle_before: u64,
        /// Reserved bytes before the request.
        reserved_before: u64,
        /// Reserved bytes the request added.
        grown_bytes: u64,
        /// The driver pool's idle blocks before the request, as [`IdleModel`] reconstructs them.
        modelled_idle: Histogram,
        /// The workspace blocks [`IdleCache`] held at the request, which the driver counts as
        /// used.
        cached_idle: Histogram,
    },
}

/// Per-runtime totals of [`allocate`]'s events and of the workspace cache.
#[derive(Debug, Default)]
pub(crate) struct Counters {
    retries: AtomicU64,
    retry_failures: AtomicU64,
    retry_trimmed_bytes: AtomicU64,
    reuse_misses: AtomicU64,
    cache_hits: AtomicU64,
    cache_misses: AtomicU64,
    cache_evicted_bytes: AtomicU64,
    cache_reclaims: AtomicU64,
}

/// A copy of [`Counters`] at one moment.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Snapshot {
    /// Allocations retried after an out-of-memory failure; each synchronized once.
    pub(crate) retries: u64,
    /// Retries that ran out of memory again.
    pub(crate) retry_failures: u64,
    /// Reserved bytes the retry trims returned to the driver.
    pub(crate) retry_trimmed_bytes: u64,
    /// Allocations that grew the pool although its idle bytes covered them.
    pub(crate) reuse_misses: u64,
    /// Workspaces served from [`IdleCache`].
    pub(crate) cache_hits: u64,
    /// Workspaces no cached block served, allocated from the pool.
    pub(crate) cache_misses: u64,
    /// Cached bytes handed back to the driver: smaller than a missed request, beyond the
    /// cache's cap, serving an allocation that would otherwise grow the pool, or before a
    /// retry.
    pub(crate) cache_evicted_bytes: u64,
    /// Allocations that would have grown the pool and were served by a cached block handed
    /// back to it instead ([`Release::Serving`]).
    pub(crate) cache_reclaims: u64,
}

impl Counters {
    pub(crate) fn snapshot(&self) -> Snapshot {
        Snapshot {
            retries: self.retries.load(Ordering::Relaxed),
            retry_failures: self.retry_failures.load(Ordering::Relaxed),
            retry_trimmed_bytes: self.retry_trimmed_bytes.load(Ordering::Relaxed),
            reuse_misses: self.reuse_misses.load(Ordering::Relaxed),
            cache_hits: self.cache_hits.load(Ordering::Relaxed),
            cache_misses: self.cache_misses.load(Ordering::Relaxed),
            cache_evicted_bytes: self.cache_evicted_bytes.load(Ordering::Relaxed),
            cache_reclaims: self.cache_reclaims.load(Ordering::Relaxed),
        }
    }

    /// One workspace request: served from the cache or not.
    pub(crate) fn note_cache(&self, hit: bool) {
        let counter = if hit {
            &self.cache_hits
        } else {
            &self.cache_misses
        };
        counter.fetch_add(1, Ordering::Relaxed);
    }

    /// Cached bytes handed back to the driver.
    pub(crate) fn note_evicted(&self, bytes: u64) {
        self.cache_evicted_bytes.fetch_add(bytes, Ordering::Relaxed);
    }

    fn note(&self, event: &Event) {
        match *event {
            Event::Retry {
                retries,
                trimmed_bytes,
                succeeded,
                ..
            } => {
                self.retries.fetch_add(retries, Ordering::Relaxed);
                self.retry_failures
                    .fetch_add(u64::from(!succeeded), Ordering::Relaxed);
                self.retry_trimmed_bytes
                    .fetch_add(trimmed_bytes, Ordering::Relaxed);
            }
            Event::ReuseMiss { .. } => {
                self.reuse_misses.fetch_add(1, Ordering::Relaxed);
            }
        }
    }
}

/// What [`allocate`] reads and updates besides the pool: the runtime's counters, and, with the
/// trace on, the idle-block model and the cached blocks the miss line prints.
pub(crate) struct Ledger<'a> {
    /// The runtime's totals.
    pub(crate) counters: &'a Counters,
    /// The driver pool's modelled idle blocks; `None` with the trace off.
    pub(crate) model: Option<&'a std::sync::Mutex<IdleModel>>,
    /// The cached workspace blocks, read when a miss is reported.
    pub(crate) cached: &'a dyn Fn() -> Histogram,
}

/// Which cached workspace blocks [`allocate`] hands back to the driver's pool.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Release {
    /// The block [`IdleCache::take`] would serve a workspace of these bytes with, if any:
    /// the request is about to grow the pool, and this block serves it instead.
    Serving(u64),
    /// Every block: the request ran out of memory.
    All,
}

fn lock<T>(mutex: &std::sync::Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|poison| poison.into_inner())
}

/// Allocate `bytes` with `alloc`, retrying once after a trim when it runs out of memory, and
/// report a request that grew the pool past idle bytes that covered it.
///
/// `alloc` is the runtime's own allocation (`alloc_zeroed`, `alloc_uninit`, `upload`), so
/// every error but out-of-memory, and an out-of-memory on the retry, is returned as it is.
/// `release_cached` hands cached workspace blocks back to the driver and returns their bytes:
/// [`Release::Serving`] when the pool's idle bytes are fewer than the request, so the pool
/// must grow unless a cached block serves it (the block is freed in stream order and the
/// request, on the same stream, reuses it), and [`Release::All`] before the retry's trim.
/// Each event is counted on the ledger's counters, and handed to `report` for the trace.
///
/// # Errors
///
/// `alloc`'s error; [`t4a_cuda_runtime::Error`] from the synchronization or the trim, which
/// report a failure of queued work the caller must see.
pub(crate) fn allocate<P: Pool, B>(
    pool: &mut P,
    bytes: usize,
    ledger: Ledger<'_>,
    mut release_cached: impl FnMut(Release) -> u64,
    report: impl FnOnce(&Event),
    mut alloc: impl FnMut(&mut P) -> t4a_cuda_runtime::Result<B>,
) -> t4a_cuda_runtime::Result<B> {
    let (mut reserved_before, mut used_before) = pool.pool_bytes();
    if reserved_before.saturating_sub(used_before) < bytes as u64
        && release_cached(Release::Serving(bytes as u64)) > 0
    {
        ledger
            .counters
            .cache_reclaims
            .fetch_add(1, Ordering::Relaxed);
        (reserved_before, used_before) = pool.pool_bytes();
    }
    #[cfg(test)]
    let first = match take_injected_failure() {
        Some(error) => Err(error),
        None => alloc(pool),
    };
    #[cfg(not(test))]
    let first = alloc(pool);
    let buffer = match first {
        Ok(buffer) => buffer,
        Err(t4a_cuda_runtime::Error::OutOfMemory { .. }) => {
            release_cached(Release::All);
            pool.synchronize()?;
            let (before_trim, _) = pool.pool_bytes();
            pool.trim_to(0)?;
            let (after_trim, used_after_trim) = pool.pool_bytes();
            if let Some(model) = ledger.model {
                if after_trim <= used_after_trim {
                    lock(model).clear();
                }
            }
            let retried = alloc(pool);
            if let (Some(model), Ok(_)) = (ledger.model, &retried) {
                let grown = pool.pool_bytes().0.saturating_sub(after_trim);
                lock(model).served(bytes as u64, grown);
            }
            let event = Event::Retry {
                bytes: bytes as u64,
                retries: 1,
                trimmed_bytes: before_trim.saturating_sub(after_trim),
                succeeded: retried.is_ok(),
            };
            ledger.counters.note(&event);
            report(&event);
            return retried;
        }
        Err(error) => return Err(error),
    };
    let idle_before = reserved_before.saturating_sub(used_before);
    let (reserved_after, _) = pool.pool_bytes();
    let grown_bytes = reserved_after.saturating_sub(reserved_before);
    let modelled_idle = ledger.model.map(|model| {
        let mut model = lock(model);
        let before = model.histogram();
        model.served(bytes as u64, grown_bytes);
        before
    });
    if grown_bytes == 0 || idle_before < bytes as u64 {
        // Served from idle memory, or the idle bytes could not have covered it.
        return Ok(buffer);
    }
    let event = Event::ReuseMiss {
        request_bytes: bytes as u64,
        idle_before,
        reserved_before,
        grown_bytes,
        modelled_idle: modelled_idle.unwrap_or_default(),
        cached_idle: (ledger.cached)(),
    };
    ledger.counters.note(&event);
    report(&event);
    Ok(buffer)
}

/// The `TENFERRO_CUDA_POOL_TRACE` line for one event, ending in the runtime's totals after it.
pub(crate) fn trace_line(event: &Event, totals: &Snapshot) -> String {
    let env = super::pool_trace::TRACE_ENV;
    let line = match event {
        Event::Retry {
            bytes,
            retries,
            trimmed_bytes,
            succeeded,
        } => format!(
            "tenferro-gpu: {env} alloc retry bytes {bytes} retries {retries} trimmed_bytes \
             {trimmed_bytes} outcome {}",
            if *succeeded { "ok" } else { "out_of_memory" }
        ),
        Event::ReuseMiss {
            request_bytes,
            idle_before,
            reserved_before,
            grown_bytes,
            modelled_idle,
            cached_idle,
        } => format!(
            "tenferro-gpu: {env} reuse miss request_bytes {request_bytes} idle_before \
             {idle_before} reserved_before {reserved_before} grown_bytes {grown_bytes} \
             modelled_idle_blocks {} cached_workspace_blocks {}",
            modelled_idle.render(),
            cached_idle.render()
        ),
    };
    format!(
        "{line} total_retries {} total_retry_failures {} total_retry_trimmed_bytes {} \
         total_reuse_misses {} total_cache_hits {} total_cache_misses {} \
         total_cache_evicted_bytes {} total_cache_reclaims {}",
        totals.retries,
        totals.retry_failures,
        totals.retry_trimmed_bytes,
        totals.reuse_misses,
        totals.cache_hits,
        totals.cache_misses,
        totals.cache_evicted_bytes,
        totals.cache_reclaims
    )
}

/// Make the next `count` calls of [`allocate`] on this thread fail their first attempt with
/// out-of-memory before asking the pool (**test-only**), so the retry runs against a real
/// pool without filling the device.
#[cfg(test)]
pub(crate) fn inject_out_of_memory(count: u64) {
    INJECTED.with(|left| left.set(count));
}

#[cfg(test)]
thread_local! {
    static INJECTED: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
fn take_injected_failure() -> Option<t4a_cuda_runtime::Error> {
    INJECTED.with(|left| {
        let count = left.get();
        (count > 0).then(|| {
            left.set(count - 1);
            t4a_cuda_runtime::Error::OutOfMemory { bytes: 0 }
        })
    })
}

#[cfg(test)]
mod tests;
