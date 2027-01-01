//! Non-timed dispatch-path counters for "Count before you time" verification.
//!
//! Only active when the non-default `path-counters` feature is enabled; default
//! and timed builds compile every recording hook out completely.

#[cfg(feature = "path-counters")]
use std::sync::atomic::{AtomicU64, Ordering};

/// Snapshot of `Map` and contraction dispatch path counts.
///
/// # Examples
///
/// ```
/// use tenferro_route_ops::path_counters::PathCounts;
///
/// let counts = PathCounts::default();
/// assert_eq!(counts.map_direct, 0);
/// ```
#[cfg(feature = "path-counters")]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PathCounts {
    /// `Map` calls executed on the direct flat-slice fast path.
    pub map_direct: u64,
    /// `Map` calls executed through `strided_kernel`.
    pub map_strided: u64,
    /// Contraction calls dispatched through the compact `MatMulKey` path.
    pub matmul_compact_key: u64,
    /// Contraction calls dispatched through the general `ContractionKey` path.
    pub contraction_general_key: u64,
    /// `Softmax` op/kernel entries executed on the host path.
    pub softmax: u64,
    /// `NegSoftmaxTanh` op/kernel entries executed through the fused native CPU kernel.
    pub neg_softmax_tanh: u64,
}

/// Snapshot of dispatch path counts for `Reduce`, `Slice`, `Reshape`, `Softmax`,
/// and `Norm`.
///
/// Kept separate from [`PathCounts`] so existing `PathCounts` struct literals
/// and patterns remain unchanged.
///
/// # Examples
///
/// ```
/// use tenferro_route_ops::path_counters::{ops_snapshot, reset};
///
/// reset();
/// assert_eq!(ops_snapshot().reduce_cached_plan, 0);
/// ```
#[cfg(feature = "path-counters")]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct OpsPathCounts {
    /// `Reduce` calls dispatched through the compact cached `ErasedReducePlan` path.
    pub reduce_cached_plan: u64,
    /// `Reduce` calls executed on the general fallback path.
    pub reduce_fallback: u64,
    /// `Slice` calls dispatched through the compact cached `ErasedSlicePlan` path.
    pub slice_cached_plan: u64,
    /// `Slice` calls executed on the general fallback compile path.
    pub slice_fallback: u64,
    /// `Reshape` calls executed on the contiguous 1D `copy_into_uninit` fast path.
    pub reshape_direct: u64,
    /// `Reshape` calls executed on the general strided copy path.
    pub reshape_strided: u64,
    /// `Softmax` calls executed on the direct contiguous unmasked row path.
    pub softmax_direct: u64,
    /// `Softmax` calls executed on the general fallback path (masked/strided/high-rank).
    pub softmax_fallback: u64,
    /// `Norm` calls executed on the direct contiguous no-affine row path.
    pub norm_direct: u64,
    /// `Norm` calls executed on the general fallback path (affine/strided/high-rank).
    pub norm_fallback: u64,
}

#[cfg(feature = "path-counters")]
static MAP_DIRECT: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "path-counters")]
static MAP_STRIDED: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "path-counters")]
static MATMUL_COMPACT_KEY: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "path-counters")]
static CONTRACTION_GENERAL_KEY: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "path-counters")]
static REDUCE_CACHED_PLAN: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "path-counters")]
static REDUCE_FALLBACK: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "path-counters")]
static SLICE_CACHED_PLAN: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "path-counters")]
static SLICE_FALLBACK: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "path-counters")]
static RESHAPE_DIRECT: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "path-counters")]
static RESHAPE_STRIDED: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "path-counters")]
static SOFTMAX_DIRECT: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "path-counters")]
static SOFTMAX_FALLBACK: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "path-counters")]
static NORM_DIRECT: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "path-counters")]
static NORM_FALLBACK: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "path-counters")]
static SOFTMAX: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "path-counters")]
static NEG_SOFTMAX_TANH: AtomicU64 = AtomicU64::new(0);

/// Resets all path counters to zero.
///
/// # Examples
///
/// ```
/// use tenferro_route_ops::path_counters::{reset, snapshot};
///
/// reset();
/// assert_eq!(snapshot().map_direct, 0);
/// ```
#[cfg(feature = "path-counters")]
pub fn reset() {
    MAP_DIRECT.store(0, Ordering::Relaxed);
    MAP_STRIDED.store(0, Ordering::Relaxed);
    MATMUL_COMPACT_KEY.store(0, Ordering::Relaxed);
    CONTRACTION_GENERAL_KEY.store(0, Ordering::Relaxed);
    REDUCE_CACHED_PLAN.store(0, Ordering::Relaxed);
    REDUCE_FALLBACK.store(0, Ordering::Relaxed);
    SLICE_CACHED_PLAN.store(0, Ordering::Relaxed);
    SLICE_FALLBACK.store(0, Ordering::Relaxed);
    RESHAPE_DIRECT.store(0, Ordering::Relaxed);
    RESHAPE_STRIDED.store(0, Ordering::Relaxed);
    SOFTMAX_DIRECT.store(0, Ordering::Relaxed);
    SOFTMAX_FALLBACK.store(0, Ordering::Relaxed);
    NORM_DIRECT.store(0, Ordering::Relaxed);
    NORM_FALLBACK.store(0, Ordering::Relaxed);
    SOFTMAX.store(0, Ordering::Relaxed);
    NEG_SOFTMAX_TANH.store(0, Ordering::Relaxed);
}

/// Returns a snapshot of all path counters.
///
/// # Examples
///
/// ```
/// use tenferro_route_ops::path_counters::{reset, snapshot};
///
/// reset();
/// let counts = snapshot();
/// assert_eq!(counts.matmul_compact_key, 0);
/// ```
#[cfg(feature = "path-counters")]
pub fn snapshot() -> PathCounts {
    PathCounts {
        map_direct: MAP_DIRECT.load(Ordering::Relaxed),
        map_strided: MAP_STRIDED.load(Ordering::Relaxed),
        matmul_compact_key: MATMUL_COMPACT_KEY.load(Ordering::Relaxed),
        contraction_general_key: CONTRACTION_GENERAL_KEY.load(Ordering::Relaxed),
        softmax: SOFTMAX.load(Ordering::Relaxed),
        neg_softmax_tanh: NEG_SOFTMAX_TANH.load(Ordering::Relaxed),
    }
}

/// Returns a snapshot of the `Reduce`, `Slice`, `Reshape`, `Softmax`, and
/// `Norm` dispatch path counters.
///
/// # Examples
///
/// ```
/// use tenferro_route_ops::path_counters::{ops_snapshot, reset};
///
/// reset();
/// let counts = ops_snapshot();
/// assert_eq!(counts.slice_cached_plan, 0);
/// ```
#[cfg(feature = "path-counters")]
pub fn ops_snapshot() -> OpsPathCounts {
    OpsPathCounts {
        reduce_cached_plan: REDUCE_CACHED_PLAN.load(Ordering::Relaxed),
        reduce_fallback: REDUCE_FALLBACK.load(Ordering::Relaxed),
        slice_cached_plan: SLICE_CACHED_PLAN.load(Ordering::Relaxed),
        slice_fallback: SLICE_FALLBACK.load(Ordering::Relaxed),
        reshape_direct: RESHAPE_DIRECT.load(Ordering::Relaxed),
        reshape_strided: RESHAPE_STRIDED.load(Ordering::Relaxed),
        softmax_direct: SOFTMAX_DIRECT.load(Ordering::Relaxed),
        softmax_fallback: SOFTMAX_FALLBACK.load(Ordering::Relaxed),
        norm_direct: NORM_DIRECT.load(Ordering::Relaxed),
        norm_fallback: NORM_FALLBACK.load(Ordering::Relaxed),
    }
}

#[inline(always)]
pub(crate) fn record_map_direct() {
    #[cfg(feature = "path-counters")]
    MAP_DIRECT.fetch_add(1, Ordering::Relaxed);
}

#[inline(always)]
pub(crate) fn record_map_strided() {
    #[cfg(feature = "path-counters")]
    MAP_STRIDED.fetch_add(1, Ordering::Relaxed);
}

#[inline(always)]
pub(crate) fn record_matmul_compact_key() {
    #[cfg(feature = "path-counters")]
    MATMUL_COMPACT_KEY.fetch_add(1, Ordering::Relaxed);
}

#[inline(always)]
pub(crate) fn record_contraction_general_key() {
    #[cfg(feature = "path-counters")]
    CONTRACTION_GENERAL_KEY.fetch_add(1, Ordering::Relaxed);
}

#[inline(always)]
pub(crate) fn record_reduce_cached_plan() {
    #[cfg(feature = "path-counters")]
    REDUCE_CACHED_PLAN.fetch_add(1, Ordering::Relaxed);
}

#[inline(always)]
pub(crate) fn record_reduce_fallback() {
    #[cfg(feature = "path-counters")]
    REDUCE_FALLBACK.fetch_add(1, Ordering::Relaxed);
}

#[inline(always)]
pub(crate) fn record_slice_cached_plan() {
    #[cfg(feature = "path-counters")]
    SLICE_CACHED_PLAN.fetch_add(1, Ordering::Relaxed);
}

#[inline(always)]
pub(crate) fn record_slice_fallback() {
    #[cfg(feature = "path-counters")]
    SLICE_FALLBACK.fetch_add(1, Ordering::Relaxed);
}

#[inline(always)]
pub(crate) fn record_reshape_direct() {
    #[cfg(feature = "path-counters")]
    RESHAPE_DIRECT.fetch_add(1, Ordering::Relaxed);
}

#[inline(always)]
pub(crate) fn record_reshape_strided() {
    #[cfg(feature = "path-counters")]
    RESHAPE_STRIDED.fetch_add(1, Ordering::Relaxed);
}

#[inline(always)]
pub(crate) fn record_softmax_direct() {
    #[cfg(feature = "path-counters")]
    SOFTMAX_DIRECT.fetch_add(1, Ordering::Relaxed);
}

#[inline(always)]
pub(crate) fn record_softmax_fallback() {
    #[cfg(feature = "path-counters")]
    SOFTMAX_FALLBACK.fetch_add(1, Ordering::Relaxed);
}

#[inline(always)]
pub(crate) fn record_norm_direct() {
    #[cfg(feature = "path-counters")]
    NORM_DIRECT.fetch_add(1, Ordering::Relaxed);
}

#[inline(always)]
pub(crate) fn record_norm_fallback() {
    #[cfg(feature = "path-counters")]
    NORM_FALLBACK.fetch_add(1, Ordering::Relaxed);
}

#[inline(always)]
pub(crate) fn record_softmax() {
    #[cfg(feature = "path-counters")]
    SOFTMAX.fetch_add(1, Ordering::Relaxed);
}

#[inline(always)]
pub(crate) fn record_neg_softmax_tanh() {
    #[cfg(feature = "path-counters")]
    NEG_SOFTMAX_TANH.fetch_add(1, Ordering::Relaxed);
}
