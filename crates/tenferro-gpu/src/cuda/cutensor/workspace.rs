//! The contraction workspace: the limit a plan is created with, and the buffer each call
//! borrows (#2998).
//!
//! **Lifetime.** A contraction borrows its workspace from the runtime's memory pool when it
//! runs and gives it back when it has been enqueued: [`run_with_workspace`] owns the buffer for
//! exactly one launch and drops it afterwards. Dropping a pool buffer enqueues
//! `cuMemFreeAsync` on the runtime's one stream, after the `cutensorContract` that used it, so
//! the release is in stream order and the pool can hand the same bytes to the next call. The
//! handle keeps no workspace between calls; only the plan cache (host-side cuTENSOR handles
//! and the limit each plan was created with) outlives a call.
//!
//! **Limit.** [`plan_limit`] decides a plan's limit from what is known when the plan is built,
//! never from a constant: the library's recommendation (`CUTENSOR_WORKSPACE_DEFAULT`), its
//! minimum (`CUTENSOR_WORKSPACE_MIN`, asked only on a fallback), and the memory the pool and
//! the device can still supply at that moment (the pool's idle reserved bytes plus
//! `cuMemGetInfo`'s free bytes, the counters `TENFERRO_CUDA_POOL_TRACE` reads). A plan takes
//! less than the recommendation only when the recommendation cannot be had, and each such
//! fallback is recorded with the condition that caused it ([`Fallback`]).
//!
//! **Per-call bytes.** The limit bounds the plan; it is not what a call borrows. Once the plan
//! is created, the library reports the workspace that plan actually needs
//! (`CUTENSOR_PLAN_REQUIRED_WORKSPACE`), and each call borrows exactly that ([`call_bytes`]).
//! Only when the library refuses that query does a call borrow the whole limit.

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

/// The bytes each call of a plan borrows, given the `limit` the plan was created with and the
/// plan's `CUTENSOR_PLAN_REQUIRED_WORKSPACE` attribute as `cutensorPlanGetAttribute` answered
/// (`Err` with the library's answer when the query was refused).
///
/// The limit only bounds what the plan may use: for the recommendation it is the library's
/// `CUTENSOR_WORKSPACE_DEFAULT` estimate, which can be well above what the chosen kernel needs.
/// Once the plan exists, the library reports the workspace it actually needs, and that is what a
/// call borrows. Without that report the call borrows the limit, as before.
///
/// The reported value is used as given, even above the limit (which the library documents it
/// is not): a call that borrows less than the plan needs cannot run, so the library's own
/// statement of what execution needs wins over the bound the plan was created with.
pub(crate) fn call_bytes(limit: u64, required: Result<u64, String>) -> u64 {
    required.unwrap_or(limit)
}

/// The `TENFERRO_CUDA_POOL_TRACE` line for a cold plan's per-call workspace: the limit it was
/// created with, the library's `CUTENSOR_PLAN_REQUIRED_WORKSPACE` answer, and what each call
/// borrows.
pub(crate) fn required_trace_line(
    plan: u64,
    limit: u64,
    required: &Result<u64, String>,
    call: u64,
) -> String {
    let required = match required {
        Ok(bytes) => bytes.to_string(),
        Err(detail) => format!("refused {detail:?}"),
    };
    format!(
        "tenferro-gpu: {} workspace at plan {plan}: limit_bytes {limit} required_bytes \
         {required} call_bytes {call}",
        super::super::pool_trace::TRACE_ENV,
    )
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
/// production that enqueues its `cuMemFreeAsync` after the launch on the same stream.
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
