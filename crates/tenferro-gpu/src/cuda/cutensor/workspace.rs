//! The contraction workspace: the limit a plan is created with, and the buffer each call
//! borrows (#2998).
//!
//! **Lifetime.** A contraction borrows its workspace from the runtime's active device allocator
//! when it runs and gives it back when it has been enqueued: [`run_with_workspace`] owns the
//! buffer for exactly one launch and drops it afterwards. Under the default `CUmemoryPool`,
//! dropping enqueues `cuMemFreeAsync` on the runtime's one stream after the `cutensorContract`
//! that used it; under `TENFERRO_CUDA_ALLOCATOR=vmm`, dropping returns the block to
//! `CachingAllocator`'s per-stream cache in stream order with no driver free. Either way, the
//! release is ordered after the launch and the active allocator can hand the bytes to the next
//! call. The handle keeps no workspace between calls; only the plan cache (host-side cuTENSOR
//! handles and the bytes each call of a plan borrows) outlives a call.
//!
//! **Limit.** [`plan_limit`] decides a plan's limit from what is known when the plan is built,
//! never from a constant: the library's recommendation (`CUTENSOR_WORKSPACE_DEFAULT`), its
//! minimum (`CUTENSOR_WORKSPACE_MIN`, asked only on a fallback), and the memory the pool and
//! the device can still supply at that moment (the pool's idle reserved bytes plus
//! `cuMemGetInfo`'s free bytes, the counters `TENFERRO_CUDA_POOL_TRACE` reads). A plan takes
//! less than the recommendation only when the recommendation cannot be had, and each such
//! fallback is recorded with the condition that caused it ([`Fallback`]).
//!
//! **Per-call bytes.** Once the plan exists, each call borrows the plan's own
//! `CUTENSOR_PLAN_REQUIRED_WORKSPACE` rather than the limit ([`call_bytes`]); the limit stays
//! what the plan is created with, so the library still chooses among the same kernels.

/// Why a plan was created with less than the library's recommendation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Fallback {
    /// `cutensorEstimateWorkspaceSize` with `CUTENSOR_WORKSPACE_DEFAULT` failed, so there is no
    /// recommendation; the plan is created with the library's minimum.
    NoRecommendation {
        /// The library's answer to the refused estimate.
        detail: String,
    },
    /// The recommendation is more than the pool's idle reserved bytes plus the device's free
    /// bytes when the plan was built, so it could not be allocated then.
    RecommendationExceedsAvailable {
        /// `CUTENSOR_WORKSPACE_DEFAULT`'s estimate.
        recommended: u64,
        /// Pool idle reserved bytes plus device free bytes when the plan was built.
        available: u64,
    },
}

impl Fallback {
    /// The condition's stable name, as the trace prints it.
    pub(crate) fn reason(&self) -> &'static str {
        match self {
            Fallback::NoRecommendation { .. } => "no_recommendation",
            Fallback::RecommendationExceedsAvailable { .. } => "recommendation_exceeds_available",
        }
    }
}

/// The workspace limit a plan is created with, and the fallback that set it, if any.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Limit {
    /// Bytes passed to `cutensorCreatePlan` as the workspace limit. Each call borrows the
    /// created plan's requirement instead when the library reports it ([`call_bytes`]).
    pub(crate) bytes: u64,
    /// The library's minimum when it was asked (on a fallback only).
    pub(crate) minimum: Option<u64>,
    /// `None` when the plan got exactly the library's recommendation.
    pub(crate) fallback: Option<Fallback>,
}

/// The workspace memory the pool and the device can still supply: the pool's idle reserved
/// bytes plus the device's free bytes, or `None` when the device's free memory is unknown.
///
/// The idle reserved bytes are an upper bound for one allocation (the pool reports no largest
/// free block), so this is the most a workspace could be served from, not a promise.
pub(crate) fn available_bytes(counters: &super::super::pool_trace::Counters) -> Option<u64> {
    let idle = counters.reserved_bytes.saturating_sub(counters.used_bytes);
    counters
        .device_free_bytes
        .map(|device_free| device_free.saturating_add(idle))
}

/// Memory available for the contraction workspace when `deferred_output_bytes` of output
/// storage has not yet been allocated (`0` when the destination is already allocated).
///
/// Planning before allocating the destination lets the workspace be borrowed first, so a large
/// transient workspace can take an existing contiguous idle run instead of watching the
/// destination split it. Subtracting `deferred_output_bytes` keeps the plan's workspace budget
/// aligned with planning after the destination was allocated, so the chosen workspace still
/// leaves room for the output allocation that immediately follows (#3030).
pub(crate) fn available_bytes_after_reserve(
    counters: &super::super::pool_trace::Counters,
    deferred_output_bytes: u64,
) -> Option<u64> {
    available_bytes(counters).map(|bytes| bytes.saturating_sub(deferred_output_bytes))
}

/// The limit for a plan whose recommendation is `recommended` (`Err` with the library's answer
/// when it could not be estimated), whose minimum `minimum` estimates on demand, with
/// `available` bytes the pool and the device could supply when the plan is built.
///
/// - A recommendation that fits `available` (or with `available` unknown) is the limit, and
///   the minimum is not asked: no fallback.
/// - No recommendation: the limit is the minimum ([`Fallback::NoRecommendation`]).
/// - A recommendation above `available`: the limit is `available`, but never under the minimum
///   (a plan cannot be created under it) and never above the recommendation
///   ([`Fallback::RecommendationExceedsAvailable`]).
///
/// # Errors
///
/// `minimum`'s error, when a fallback needs the minimum and it cannot be estimated either.
pub(crate) fn plan_limit<E>(
    recommended: Result<u64, String>,
    minimum: impl FnOnce() -> Result<u64, E>,
    available: Option<u64>,
) -> Result<Limit, E> {
    match recommended {
        Err(detail) => {
            let minimum = minimum()?;
            Ok(Limit {
                bytes: minimum,
                minimum: Some(minimum),
                fallback: Some(Fallback::NoRecommendation { detail }),
            })
        }
        Ok(recommended) => match available {
            Some(available) if recommended > available => {
                let minimum = minimum()?;
                Ok(Limit {
                    bytes: available.max(minimum).min(recommended),
                    minimum: Some(minimum),
                    fallback: Some(Fallback::RecommendationExceedsAvailable {
                        recommended,
                        available,
                    }),
                })
            }
            _ => Ok(Limit {
                bytes: recommended,
                minimum: None,
                fallback: None,
            }),
        },
    }
}

/// The bytes each call of a created plan borrows: the plan's `CUTENSOR_PLAN_REQUIRED_WORKSPACE`
/// when the library reports it (`required` is `Ok`), otherwise `limit`, the workspace limit the
/// plan was created with.
///
/// The limit is an *estimate* made before the plan chose its kernel
/// (`cutensorEstimateWorkspaceSize`, [`plan_limit`]); the attribute is what the created plan
/// needs to run. On the #3030 A100 spike (n30m14 complex64) the largest plan's limit was
/// 8 656 076 992 bytes (8 GiB + 63.1 MiB) and its requirement 8 589 967 360 bytes (8 GiB + 32 KiB),
/// and 15 of 105 plans needed less than their limit. cuTENSOR documents the attribute as the
/// "exact required workspace in bytes that is needed to execute the plan", so a reported value
/// is taken as it is, even in the (undocumented) case that it exceeds the limit: running a plan
/// with less than it needs is not something the library defines. A failed query keeps the
/// limit, which the plan was created with and therefore can always run against.
pub(crate) fn call_bytes(limit: u64, required: Result<u64, String>) -> u64 {
    required.unwrap_or(limit)
}

/// The `TENFERRO_CUDA_POOL_TRACE` line for a plan that fell back, numbered by the handle's
/// cold-plan count.
pub(crate) fn trace_line(plan: u64, limit: &Limit) -> String {
    let Some(fallback) = &limit.fallback else {
        return String::new();
    };
    let minimum = limit
        .minimum
        .map_or_else(|| "n/a".to_owned(), |value| value.to_string());
    let condition = match fallback {
        Fallback::NoRecommendation { detail } => format!("detail {detail:?}"),
        Fallback::RecommendationExceedsAvailable {
            recommended,
            available,
        } => format!("recommended_bytes {recommended} available_bytes {available}"),
    };
    format!(
        "tenferro-gpu: {} workspace fallback at plan {plan}: reason {} {condition} \
         minimum_bytes {minimum} limit_bytes {}",
        super::super::pool_trace::TRACE_ENV,
        fallback.reason(),
        limit.bytes
    )
}

/// How many plans of one handle fell back, per condition, and the last fallback.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub(crate) struct FallbackLog {
    pub(crate) no_recommendation: u64,
    pub(crate) recommendation_exceeds_available: u64,
    pub(crate) last: Option<Fallback>,
}

impl FallbackLog {
    /// Count `limit`'s fallback, if it has one.
    pub(crate) fn record(&mut self, limit: &Limit) {
        let Some(fallback) = &limit.fallback else {
            return;
        };
        match fallback {
            Fallback::NoRecommendation { .. } => self.no_recommendation += 1,
            Fallback::RecommendationExceedsAvailable { .. } => {
                self.recommendation_exceeds_available += 1;
            }
        }
        self.last = Some(fallback.clone());
    }
}

/// Where a contraction borrows its workspace from: the runtime's memory pool in production.
pub(crate) trait WorkspacePool {
    /// A borrowed workspace. Dropping it gives the bytes back to the pool, in the order of the
    /// work already enqueued against it.
    type Buffer;
    /// Why a workspace could not be borrowed or used.
    type Error;
    /// Borrow at least `bytes` (never called with zero).
    ///
    /// # Errors
    ///
    /// The pool's refusal, e.g. when it cannot supply `bytes`.
    fn take(&mut self, bytes: u64) -> Result<Self::Buffer, Self::Error>;
    /// Bytes `buffer` holds.
    fn len(buffer: &Self::Buffer) -> u64;
    /// The error for a buffer smaller than the plan's limit.
    fn too_small(needed: u64, got: u64) -> Self::Error;
}

/// Borrow `bytes` of workspace from `pool`, run `launch` against it, and give it back.
///
/// `launch` receives `None` for a zero-byte limit (the library takes a null workspace then), and
/// otherwise a buffer of at least `bytes`, so a plan never runs against less than the limit it
/// was created with. The buffer is dropped when `launch` returns, success or failure: in
/// production that enqueues `cuMemFreeAsync` after the launch on the same stream under the
/// default `CUmemoryPool`, or returns the block to `CachingAllocator`'s per-stream cache in
/// stream order with no driver free under `TENFERRO_CUDA_ALLOCATOR=vmm`.
///
/// # Errors
///
/// The pool's refusal to supply `bytes`, a buffer smaller than `bytes`, or `launch`'s error.
pub(crate) fn run_with_workspace<P: WorkspacePool, R>(
    pool: &mut P,
    bytes: u64,
    launch: impl FnOnce(Option<&P::Buffer>) -> Result<R, P::Error>,
) -> Result<R, P::Error> {
    if bytes == 0 {
        return launch(None);
    }
    let buffer = pool.take(bytes)?;
    let got = P::len(&buffer);
    if got < bytes {
        return Err(P::too_small(bytes, got));
    }
    let result = launch(Some(&buffer));
    drop(buffer);
    result
}

/// Borrow `workspace_bytes` from `pool` before allocating the output via `alloc_output`, run
/// `launch` against both, and release the workspace deterministically as soon as `launch`
/// returns (success or failure) or if `alloc_output` fails.
///
/// The ordering is load-bearing for coalescing/VMM allocators (#3030): borrowing the transient
/// workspace first lets a large workspace (e.g. 8 GiB on n30m14) take an existing contiguous
/// idle run instead of letting the long-lived output split it first and force segment growth.
/// Because the workspace is dropped immediately after the launch is enqueued while the output
/// stays live, its bytes return to the allocator in stream order.
///
/// # Errors
///
/// The pool's refusal to supply `workspace_bytes`, a workspace buffer smaller than
/// `workspace_bytes`, `alloc_output`'s error, or `launch`'s error.
pub(crate) fn run_with_workspace_before_output<P: WorkspacePool, O>(
    pool: &mut P,
    workspace_bytes: u64,
    alloc_output: impl FnOnce(&mut P) -> Result<O, P::Error>,
    launch: impl FnOnce(Option<&P::Buffer>, &O) -> Result<(), P::Error>,
) -> Result<O, P::Error> {
    let workspace = if workspace_bytes == 0 {
        None
    } else {
        let buffer = pool.take(workspace_bytes)?;
        let got = P::len(&buffer);
        if got < workspace_bytes {
            return Err(P::too_small(workspace_bytes, got));
        }
        Some(buffer)
    };
    let output = alloc_output(pool)?;
    let result = launch(workspace.as_ref(), &output);
    drop(workspace);
    result.map(|()| output)
}

#[cfg(test)]
mod tests;
