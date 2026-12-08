//! What the device pool does when an allocation cannot reuse its idle memory (#2998).
//!
//! Every device allocation this crate makes from the runtime's memory pool goes through
//! [`allocate`]. The pool is the driver's stream-ordered `CUmemoryPool`: it serves a request
//! from an idle reserved block that holds it, and otherwise maps new device memory. Two things
//! follow from that, and this module handles both with the numbers the call has at hand (the
//! request's size and the pool's reserved and used bytes before and after it), not with a
//! size class or a fixed constant.
//!
//! **A request no idle block holds grows the pool even when the idle bytes would cover it.**
//! The driver reports no block sizes, only reserved and used bytes, so this is seen after the
//! fact: the request was no larger than the idle bytes before it, and reserved still grew. On
//! the owner's A100 trace of #3010 the pool held three 8 GiB segments and 1.16 GiB of small
//! ones at contraction 117, one segment live; contraction 118 asked for an 8 GiB output and
//! a cuTENSOR workspace of 8 GiB + 64 MiB. The output took an idle 8 GiB segment, the
//! workspace fitted neither the remaining 8 GiB segment nor the small ones, and the pool
//! mapped 8,657,043,456 bytes (exactly 8 GiB + 64 MiB) beside 9.4 GB it could not use. The
//! release threshold (90 % of the device, [`super::runtime`]) then kept those stranded
//! segments for the rest of the process. A *reuse miss* is that event: after it, the idle
//! memory that existed before it is trimmed back to the driver until the pool is no larger
//! than before the request (`cuMemPoolTrimTo(reserved_before)`), so the miss replaces the
//! stranded blocks instead of adding to them. A trim can only release blocks whose
//! stream-ordered free has completed, so the trim is tried at once and, when that leaves
//! the pool larger than before, once more after a stream synchronization.
//!
//! **An allocation that fails is retried once after a trim.** This is the shape of PyTorch's
//! `cudaMallocAsync` backend (`c10/cuda/CUDAMallocAsyncAllocator.cpp`, `mallocAsync`): on
//! `CUDA_ERROR_OUT_OF_MEMORY` synchronize the stream, `cuMemPoolTrimTo(0)`, and retry exactly
//! once. The retention budget the pool keeps idle is then a ceiling that gives way under
//! pressure instead of turning a fitting request into an out-of-memory error.
//!
//! Both events are counted on the runtime ([`Counters`]) and, with
//! `TENFERRO_CUDA_POOL_TRACE` on, each prints one line ([`trace_line`]) with the request,
//! the retry count and the bytes the trim returned.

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

/// One event of [`allocate`] that the trace reports.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Event {
    /// The first attempt ran out of memory; the pool was synchronized, trimmed to zero and
    /// asked once more.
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
        bytes: u64,
        /// The pool's idle bytes (reserved minus used) before the request.
        idle_before: u64,
        /// Reserved bytes before the request.
        reserved_before: u64,
        /// Reserved bytes the request added.
        grown_bytes: u64,
        /// Reserved bytes the trims returned to the driver.
        trimmed_bytes: u64,
        /// Whether the second trim needed a stream synchronization.
        synchronized: bool,
    },
}

/// Per-runtime totals of [`allocate`]'s events.
#[derive(Debug, Default)]
pub(crate) struct Counters {
    retries: AtomicU64,
    retry_failures: AtomicU64,
    retry_trimmed_bytes: AtomicU64,
    reuse_misses: AtomicU64,
    reuse_trimmed_bytes: AtomicU64,
    synchronizations: AtomicU64,
}

/// A copy of [`Counters`] at one moment.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Snapshot {
    /// Allocations retried after an out-of-memory failure.
    pub(crate) retries: u64,
    /// Retries that ran out of memory again.
    pub(crate) retry_failures: u64,
    /// Reserved bytes the retry trims returned to the driver.
    pub(crate) retry_trimmed_bytes: u64,
    /// Allocations that grew the pool although its idle bytes covered them.
    pub(crate) reuse_misses: u64,
    /// Reserved bytes the reuse-miss trims returned to the driver.
    pub(crate) reuse_trimmed_bytes: u64,
    /// Stream synchronizations [`allocate`] ran (retries and second miss trims).
    pub(crate) synchronizations: u64,
}

impl Counters {
    pub(crate) fn snapshot(&self) -> Snapshot {
        Snapshot {
            retries: self.retries.load(Ordering::Relaxed),
            retry_failures: self.retry_failures.load(Ordering::Relaxed),
            retry_trimmed_bytes: self.retry_trimmed_bytes.load(Ordering::Relaxed),
            reuse_misses: self.reuse_misses.load(Ordering::Relaxed),
            reuse_trimmed_bytes: self.reuse_trimmed_bytes.load(Ordering::Relaxed),
            synchronizations: self.synchronizations.load(Ordering::Relaxed),
        }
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
                self.synchronizations.fetch_add(1, Ordering::Relaxed);
            }
            Event::ReuseMiss {
                trimmed_bytes,
                synchronized,
                ..
            } => {
                self.reuse_misses.fetch_add(1, Ordering::Relaxed);
                self.reuse_trimmed_bytes
                    .fetch_add(trimmed_bytes, Ordering::Relaxed);
                self.synchronizations
                    .fetch_add(u64::from(synchronized), Ordering::Relaxed);
            }
        }
    }
}

/// Allocate `bytes` with `alloc`, retrying once after a trim when it runs out of memory and
/// trimming stranded idle memory when it grew the pool past idle bytes that covered it.
///
/// `alloc` is the runtime's own allocation (`alloc_zeroed`, `alloc_uninit`, `upload`), so
/// every error but out-of-memory, and an out-of-memory on the retry, is returned as it is.
/// Each event is counted on `counters`, and handed to `report` for the trace.
///
/// # Errors
///
/// `alloc`'s error; [`t4a_cuda_runtime::Error`] from the synchronization or the trim, which
/// report a failure of queued work the caller must see.
pub(crate) fn allocate<P: Pool, B>(
    pool: &mut P,
    bytes: usize,
    counters: &Counters,
    report: impl FnOnce(&Event),
    mut alloc: impl FnMut(&mut P) -> t4a_cuda_runtime::Result<B>,
) -> t4a_cuda_runtime::Result<B> {
    let (reserved_before, used_before) = pool.pool_bytes();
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
            pool.synchronize()?;
            let (before_trim, _) = pool.pool_bytes();
            pool.trim_to(0)?;
            let (after_trim, _) = pool.pool_bytes();
            let retried = alloc(pool);
            let event = Event::Retry {
                bytes: bytes as u64,
                retries: 1,
                trimmed_bytes: before_trim.saturating_sub(after_trim),
                succeeded: retried.is_ok(),
            };
            counters.note(&event);
            report(&event);
            return retried;
        }
        Err(error) => return Err(error),
    };
    let idle_before = reserved_before.saturating_sub(used_before);
    let (reserved_after, _) = pool.pool_bytes();
    if reserved_after <= reserved_before || idle_before < bytes as u64 {
        // Served from idle memory, or the idle bytes could not have covered it: either way
        // the pool holds nothing it could not use for this request.
        return Ok(buffer);
    }
    let keep = usize::try_from(reserved_before).unwrap_or(usize::MAX);
    pool.trim_to(keep)?;
    let (mut reserved_now, _) = pool.pool_bytes();
    let synchronized = reserved_now > reserved_before;
    if synchronized {
        // The stranded blocks' frees may not have completed yet; wait for them and trim again.
        pool.synchronize()?;
        pool.trim_to(keep)?;
        reserved_now = pool.pool_bytes().0;
    }
    let event = Event::ReuseMiss {
        bytes: bytes as u64,
        idle_before,
        reserved_before,
        grown_bytes: reserved_after - reserved_before,
        trimmed_bytes: reserved_after.saturating_sub(reserved_now),
        synchronized,
    };
    counters.note(&event);
    report(&event);
    Ok(buffer)
}

/// The `TENFERRO_CUDA_POOL_TRACE` line for one event, ending in the runtime's totals after it.
pub(crate) fn trace_line(event: &Event, totals: &Snapshot) -> String {
    let env = super::pool_trace::TRACE_ENV;
    let line = match *event {
        Event::Retry {
            bytes,
            retries,
            trimmed_bytes,
            succeeded,
        } => format!(
            "tenferro-gpu: {env} alloc retry bytes {bytes} retries {retries} trimmed_bytes \
             {trimmed_bytes} outcome {}",
            if succeeded { "ok" } else { "out_of_memory" }
        ),
        Event::ReuseMiss {
            bytes,
            idle_before,
            reserved_before,
            grown_bytes,
            trimmed_bytes,
            synchronized,
        } => format!(
            "tenferro-gpu: {env} reuse miss bytes {bytes} idle_before {idle_before} \
             reserved_before {reserved_before} grown_bytes {grown_bytes} trimmed_bytes \
             {trimmed_bytes} synchronized {synchronized}"
        ),
    };
    format!(
        "{line} total_retries {} total_retry_failures {} total_retry_trimmed_bytes {} \
         total_reuse_misses {} total_reuse_trimmed_bytes {} total_synchronizations {}",
        totals.retries,
        totals.retry_failures,
        totals.retry_trimmed_bytes,
        totals.reuse_misses,
        totals.reuse_trimmed_bytes,
        totals.synchronizations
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
