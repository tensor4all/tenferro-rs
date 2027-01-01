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

#[cfg(feature = "path-counters")]
static MAP_DIRECT: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "path-counters")]
static MAP_STRIDED: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "path-counters")]
static MATMUL_COMPACT_KEY: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "path-counters")]
static CONTRACTION_GENERAL_KEY: AtomicU64 = AtomicU64::new(0);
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
pub(crate) fn record_softmax() {
    #[cfg(feature = "path-counters")]
    SOFTMAX.fetch_add(1, Ordering::Relaxed);
}

#[inline(always)]
pub(crate) fn record_neg_softmax_tanh() {
    #[cfg(feature = "path-counters")]
    NEG_SOFTMAX_TANH.fetch_add(1, Ordering::Relaxed);
}
