//! The contraction workspace: the limit a plan is created with, and the buffer each call
//! borrows (#2998).
//!
//! **Lifetime.** A contraction borrows its workspace when it runs and gives it back when it has
//! been enqueued: [`run_with_workspace`] owns the buffer for exactly one launch and drops it
//! afterwards. The buffer comes from the runtime's workspace cache (`IdleCache` in
//! `cuda/pool_reuse.rs`) when a cached block holds it best fit, and otherwise from the memory
//! pool. Dropping it does not free it: the block goes back to the workspace cache, and the
//! next contraction whose workspace it fits reuses it. That reuse is in stream order, because
//! the `cutensorContract` that used the block and every later use of it are enqueued on the
//! runtime's one stream. A cached block returns to the driver's pool (`cuMemFreeAsync`) only
//! when a larger workspace the cache cannot serve evicts the blocks smaller than it, when the
//! cache's byte cap does not keep it, when a pooled allocation that would otherwise grow the
//! pool takes it back, when an allocation runs out of memory and its retry drains the cache,
//! or when `CudaRuntime::trim_pool` drains it. The handle itself keeps no workspace between calls;
//! the plan cache (host-side cuTENSOR handles and the limit each plan was created with) and
//! the runtime's workspace cache outlive a call.
//!
//! **Limit.** [`plan_limit`] decides a plan's limit from what is known when the plan is built,
//! never from a constant: the library's recommendation (`CUTENSOR_WORKSPACE_DEFAULT`), its
//! minimum (`CUTENSOR_WORKSPACE_MIN`, asked only on a fallback), and the memory the pool, the
//! workspace cache and the device can still supply at that moment (the pool's idle reserved
//! bytes plus `cuMemGetInfo`'s free bytes, the counters `TENFERRO_CUDA_POOL_TRACE` reads, plus
//! the bytes of the cached workspace blocks, which the pool counts as used). A plan takes
//! less than the recommendation only when the recommendation cannot be had, and each such
//! fallback is recorded with the condition that caused it ([`Fallback`]).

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
    /// bytes plus the cached workspace blocks when the plan was built, so it could not be
    /// allocated then.
    RecommendationExceedsAvailable {
        /// `CUTENSOR_WORKSPACE_DEFAULT`'s estimate.
        recommended: u64,
        /// Pool idle reserved bytes plus device free bytes plus cached workspace bytes when the
        /// plan was built.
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
    /// Bytes passed to `cutensorCreatePlan` as the workspace limit; also what each call
    /// borrows.
    pub(crate) bytes: u64,
    /// The library's minimum when it was asked (on a fallback only).
    pub(crate) minimum: Option<u64>,
    /// `None` when the plan got exactly the library's recommendation.
    pub(crate) fallback: Option<Fallback>,
}

/// The workspace memory the pool and the device can still supply: the pool's idle reserved
/// bytes plus the device's free bytes, or `None` when the device's free memory is unknown.
///
/// The caller (`cuda/cutensor.rs`) adds the bytes of the cached workspace blocks, which the
/// pool counts as used but which serve a workspace, so the `available` a plan is built with
/// and a fallback reports includes them.
///
/// The idle reserved bytes are an upper bound for one allocation (the pool reports no largest
/// free block), so this is the most a workspace could be served from, not a promise.
pub(crate) fn available_bytes(counters: &super::super::pool_trace::Counters) -> Option<u64> {
    let idle = counters.reserved_bytes.saturating_sub(counters.used_bytes);
    counters
        .device_free_bytes
        .map(|device_free| device_free.saturating_add(idle))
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
/// production that returns the block to the runtime's workspace cache, where the next launch
/// on the same stream can take it.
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

#[cfg(test)]
mod tests;
