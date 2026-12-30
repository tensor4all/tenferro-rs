//! Per-NUMA-node [`CpuEngine`] construction (`CpuEngine::per_numa_node`).
//!
//! Builds one [`CpuEngine`] per NUMA node from [`threadteam::Topology::nodes`]
//! and [`threadteam::PoolBuilder::cpus`] with [`threadteam::ProcBind::Close`]
//! (never `Spread` across nodes). Work distribution across the returned engines
//! stays the caller's job, and each engine's [`BufferPool`](crate::BufferPool)
//! remains engine-owned and empty at construction so working buffers are
//! created and first-touched by that engine's own team rather than on the main
//! thread.

use std::fmt;

use threadteam::{CoreId, NodeKey, ProcBind, Topology};

use crate::{CpuBatchPolicy, CpuEngine, CpuPlanCache, Pool};

fn format_core_ids(cpus: &[CoreId]) -> String {
    cpus.iter()
        .map(|cpu| cpu.get().to_string())
        .collect::<Vec<_>>()
        .join(", ")
}

/// Errors returned by [`CpuEngine::per_numa_node`].
///
/// Construction fails as a whole: if any allowed CPU cannot be classified by
/// the topology, or if any node's pool fails to build, no partial set of
/// engines is returned.
///
/// # Examples
///
/// ```
/// use tenferro_cpu::threadteam::CoreId;
/// use tenferro_cpu::PerNumaNodeError;
///
/// let err = PerNumaNodeError::UnclassifiedCpus {
///     cpus: vec![CoreId::new(7)],
/// };
/// assert!(err.to_string().contains('7'));
/// ```
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum PerNumaNodeError {
    /// One or more allowed CPUs were not claimed by any NUMA node in the
    /// topology.
    ///
    /// Unclassified CPUs are never silently dropped: the whole call fails and
    /// names the unclassified CPUs in ascending OS CPU id order.
    #[error("topology did not classify CPUs: {}", format_core_ids(.cpus))]
    UnclassifiedCpus {
        /// The CPUs that no node in the topology claimed, ascending by OS id.
        cpus: Vec<CoreId>,
    },
    /// The allowed CPU set was empty.
    #[error("per-NUMA-node engine construction requires at least one CPU")]
    EmptyCpuSet,
    /// An explicit allowed CPU set named the same CPU more than once.
    #[error("CPU {} is named more than once in the allowed CPU set", .0.get())]
    DuplicateCpu(CoreId),
    /// A per-node thread cap of zero was requested.
    #[error("per-node thread cap must be at least one")]
    ZeroThreadsPerNode,
    /// Building the [`Pool`] for one NUMA node failed.
    #[error("failed to build CPU pool for NUMA node {node:?}: {source}")]
    PoolBuild {
        /// The NUMA node whose pool could not be built.
        node: NodeKey,
        /// The underlying `threadteam` pool-build error.
        #[source]
        source: threadteam::Error,
    },
    /// The pinned pool for one NUMA node could not reserve all of its workers
    /// as a team within the reservation retry budget.
    ///
    /// The engine is not downgraded to unpinned serial execution, because that
    /// would silently discard the node's CPU set.
    #[error("CPU pool for NUMA node {node:?} could not reserve its {threads}-worker team")]
    TeamReservation {
        /// The NUMA node whose team could not be reserved.
        node: NodeKey,
        /// The width of the pool whose team was refused.
        threads: usize,
    },
    /// No explicit CPU set was given and the calling thread's affinity mask
    /// could not be read (Linux: `Cpus_allowed_list` missing, unreadable or
    /// malformed in procfs).
    ///
    /// The call fails instead of substituting every CPU of the topology, which
    /// could silently widen the engines beyond the CPUs the caller may use and
    /// hide CPUs the topology omits from
    /// [`PerNumaNodeError::UnclassifiedCpus`]. Pass the allowed CPUs explicitly
    /// with [`PerNumaNodeOptions::with_cpus`].
    #[error(
        "the calling thread's CPU affinity mask could not be read; pass the allowed CPUs with PerNumaNodeOptions::with_cpus"
    )]
    AffinityMaskUnavailable,
}

/// Configuration for [`CpuEngine::per_numa_node`].
///
/// By default, [`CpuEngine::per_numa_node`] detects the host topology via
/// [`Topology::detect`] and partitions the calling thread's allowed CPUs (on
/// Linux, the calling thread's affinity mask; elsewhere, every CPU listed by
/// the topology) across its NUMA nodes. On Linux an unreadable mask fails with
/// [`PerNumaNodeError::AffinityMaskUnavailable`] rather than falling back to
/// the topology's CPU list. The mask is read from `/proc/thread-self/status`;
/// on kernels without it (before 3.17) `/proc/self/status` is used, which
/// reports the main thread's mask, so a caller that narrowed only its own
/// thread there should pass [`PerNumaNodeOptions::with_cpus`].
///
/// Each node receives one [`CpuEngine`] pinned to that node's CPUs via
/// [`threadteam::PoolBuilder::cpus`] and [`ProcBind::Close`] (never
/// [`ProcBind::Spread`] across nodes). Node widths may differ.
///
/// # Examples
///
/// ```
/// use tenferro_cpu::{CpuEngine, PerNumaNodeOptions};
///
/// let engines = CpuEngine::per_numa_node(PerNumaNodeOptions::default())?;
/// assert!(!engines.is_empty());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, Default)]
pub struct PerNumaNodeOptions {
    topology: Option<Topology>,
    cpus: Option<Vec<CoreId>>,
    max_threads_per_node: Option<usize>,
    stack_size: Option<usize>,
    plan_cache: Option<CpuPlanCache>,
    batch_policy: Option<CpuBatchPolicy>,
}

impl fmt::Debug for PerNumaNodeOptions {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PerNumaNodeOptions")
            .field("has_topology", &self.topology.is_some())
            .field("cpus", &self.cpus)
            .field("max_threads_per_node", &self.max_threads_per_node)
            .field("stack_size", &self.stack_size)
            .field("has_plan_cache", &self.plan_cache.is_some())
            .field("batch_policy", &self.batch_policy)
            .finish_non_exhaustive()
    }
}

impl PerNumaNodeOptions {
    /// Default options: detect the host topology and build one engine per
    /// active NUMA node over the calling thread's allowed CPUs.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_cpu::{CpuEngine, PerNumaNodeOptions};
    ///
    /// let engines = CpuEngine::per_numa_node(PerNumaNodeOptions::new())?;
    /// assert!(!engines.is_empty());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Use `topology` instead of calling [`Topology::detect`].
    ///
    /// Useful in tests with an injected multi-node topology or on hosts whose
    /// sysfs topology is missing or inaccurate. Unless
    /// [`with_cpus`](Self::with_cpus) is also set, every CPU in the calling
    /// thread's affinity mask (on Linux) must be classified by `topology`, or
    /// [`CpuEngine::per_numa_node`] returns
    /// [`PerNumaNodeError::UnclassifiedCpus`].
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_cpu::threadteam::Topology;
    /// use tenferro_cpu::{CpuEngine, PerNumaNodeOptions};
    ///
    /// let default_engines = CpuEngine::per_numa_node(PerNumaNodeOptions::default())?;
    /// let cpu = default_engines[0]
    ///     .1
    ///     .topology()
    ///     .expect("per-node engine exposes its topology")
    ///     .nodes()
    ///     .next()
    ///     .expect("node has at least one CPU")
    ///     .1[0];
    /// let single = Topology::from_cpu_sets(&[&[cpu]], &[&[cpu]], &[&[cpu]], &[&[cpu]], &[])?;
    /// let options = PerNumaNodeOptions::new()
    ///     .with_topology(single)
    ///     .with_cpus([cpu]);
    /// let engines = CpuEngine::per_numa_node(options)?;
    /// assert_eq!(engines.len(), 1);
    /// assert_eq!(engines[0].1.num_threads(), 1);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use = "returns updated options; assign `let options = options.with_topology(topology);`"]
    pub fn with_topology(mut self, topology: Topology) -> Self {
        self.topology = Some(topology);
        self
    }

    /// Partition `cpus` across the topology's NUMA nodes instead of reading
    /// the calling thread's full affinity mask.
    ///
    /// Every CPU in `cpus` must be classified by the topology (and lie in the
    /// calling thread's affinity mask on Linux). Duplicates are rejected with
    /// [`PerNumaNodeError::DuplicateCpu`], an empty slice with
    /// [`PerNumaNodeError::EmptyCpuSet`], and any CPU not claimed by a node
    /// with [`PerNumaNodeError::UnclassifiedCpus`].
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_cpu::{CpuEngine, PerNumaNodeOptions};
    ///
    /// let default_engines = CpuEngine::per_numa_node(PerNumaNodeOptions::default())?;
    /// let cpu = default_engines[0]
    ///     .1
    ///     .topology()
    ///     .expect("per-node engine exposes its topology")
    ///     .nodes()
    ///     .next()
    ///     .expect("node has at least one CPU")
    ///     .1[0];
    /// let options = PerNumaNodeOptions::new().with_cpus([cpu]);
    /// let engines = CpuEngine::per_numa_node(options)?;
    /// assert_eq!(engines.len(), 1);
    /// assert_eq!(engines[0].1.num_threads(), 1);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use = "returns updated options; assign `let options = options.with_cpus(cpus);`"]
    pub fn with_cpus(mut self, cpus: impl AsRef<[CoreId]>) -> Self {
        self.cpus = Some(cpus.as_ref().to_vec());
        self
    }

    /// Cap the worker thread count of each per-node engine to at most
    /// `max_threads` (`min(node_cpus.len(), max_threads)`).
    ///
    /// Zero is rejected by [`CpuEngine::per_numa_node`] with
    /// [`PerNumaNodeError::ZeroThreadsPerNode`].
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_cpu::{CpuEngine, PerNumaNodeOptions};
    ///
    /// let options = PerNumaNodeOptions::new().with_max_threads_per_node(1);
    /// let engines = CpuEngine::per_numa_node(options)?;
    /// assert!(engines.iter().all(|(_, engine)| engine.num_threads() == 1));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use = "returns updated options; assign `let options = options.with_max_threads_per_node(n);`"]
    pub fn with_max_threads_per_node(mut self, max_threads: usize) -> Self {
        self.max_threads_per_node = Some(max_threads);
        self
    }

    /// Override the worker stack size in bytes forwarded to
    /// [`threadteam::PoolBuilder::stack_size`] (default is `threadteam`'s
    /// 16 MiB, sized for recursive linalg providers).
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_cpu::{CpuEngine, PerNumaNodeOptions};
    ///
    /// let options = PerNumaNodeOptions::new()
    ///     .with_max_threads_per_node(1)
    ///     .with_stack_size(8 << 20);
    /// let engines = CpuEngine::per_numa_node(options)?;
    /// assert!(!engines.is_empty());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use = "returns updated options; assign `let options = options.with_stack_size(bytes);`"]
    pub fn with_stack_size(mut self, bytes: usize) -> Self {
        self.stack_size = Some(bytes);
        self
    }

    /// Share `plans` across every constructed per-node engine via
    /// [`CpuEngine::with_plan_cache`].
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_cpu::{CpuEngine, CpuPlanCache, PerNumaNodeOptions};
    ///
    /// let plans = CpuPlanCache::new();
    /// let options = PerNumaNodeOptions::new()
    ///     .with_max_threads_per_node(1)
    ///     .with_plan_cache(plans.clone());
    /// let engines = CpuEngine::per_numa_node(options)?;
    /// assert!(engines.iter().all(|(_, e)| e.plan_cache().shares_with(&plans)));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use = "returns updated options; assign `let options = options.with_plan_cache(plans);`"]
    pub fn with_plan_cache(mut self, plans: CpuPlanCache) -> Self {
        self.plan_cache = Some(plans);
        self
    }

    /// Install `policy` as the default [`CpuBatchPolicy`] on every constructed
    /// per-node engine via [`CpuEngine::with_batch_policy`].
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_cpu::{CpuBatchPolicy, CpuBatchStrategy, CpuEngine, PerNumaNodeOptions};
    ///
    /// let policy = CpuBatchPolicy::new(CpuBatchStrategy::Sequential);
    /// let options = PerNumaNodeOptions::new()
    ///     .with_max_threads_per_node(1)
    ///     .with_batch_policy(policy);
    /// let engines = CpuEngine::per_numa_node(options)?;
    /// assert!(engines.iter().all(|(_, e)| e.batch_policy() == policy));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use = "returns updated options; assign `let options = options.with_batch_policy(policy);`"]
    pub fn with_batch_policy(mut self, policy: CpuBatchPolicy) -> Self {
        self.batch_policy = Some(policy);
        self
    }
}

impl CpuEngine {
    /// Build one [`CpuEngine`] per NUMA node from [`Topology::nodes`] and
    /// [`threadteam::PoolBuilder::cpus`].
    ///
    /// Each returned `(NodeKey, CpuEngine)` pair owns a pool pinned to that
    /// node's allowed CPUs with [`ProcBind::Close`] (never [`ProcBind::Spread`]
    /// across nodes). [`NodeKey`] is [`threadteam::NodeKey`], re-exported both
    /// at [`crate::NodeKey`] and [`crate::threadteam::NodeKey`].
    ///
    /// - Engines may have unequal widths (for example under a partial affinity
    ///   mask or an asymmetric topology).
    /// - Construction fails as a whole before starting any pool when any
    ///   allowed CPU cannot be classified by the topology
    ///   ([`PerNumaNodeError::UnclassifiedCpus`]); CPUs are never silently
    ///   dropped.
    /// - Work distribution across the returned engines is the caller's
    ///   responsibility; this helper only constructs the engines.
    /// - Each engine owns its own [`BufferPool`](crate::BufferPool) and
    ///   contraction workspaces, left empty at construction (no working
    ///   buffers are allocated or first-touched on the calling thread). Move
    ///   each engine to its node's driving thread or run its operations on its
    ///   own team so working buffers and recycled outputs are first-touched on
    ///   that NUMA node.
    ///
    /// # Errors
    ///
    /// Returns:
    /// - [`PerNumaNodeError::UnclassifiedCpus`] when one or more allowed CPUs
    ///   are not claimed by any node in the topology;
    /// - [`PerNumaNodeError::EmptyCpuSet`] when the allowed CPU set is empty;
    /// - [`PerNumaNodeError::DuplicateCpu`] when an explicit CPU set repeats a
    ///   CPU;
    /// - [`PerNumaNodeError::ZeroThreadsPerNode`] when
    ///   [`PerNumaNodeOptions::with_max_threads_per_node`] is set to `0`;
    /// - [`PerNumaNodeError::PoolBuild`] when building a node's [`Pool`] fails
    ///   (for example a CPU outside the calling thread's affinity mask on
    ///   Linux);
    /// - [`PerNumaNodeError::TeamReservation`] when a multi-CPU node's pool
    ///   cannot reserve its team within the retry budget (the engine is never
    ///   silently downgraded to unpinned serial execution);
    /// - [`PerNumaNodeError::AffinityMaskUnavailable`] when no explicit CPU set
    ///   is given and the calling thread's affinity mask cannot be read on
    ///   Linux (the topology's CPU list is never substituted for it).
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_cpu::{CpuEngine, PerNumaNodeOptions};
    /// use tenferro_tensor::{Tensor, TensorElementwise, TensorRead};
    ///
    /// let mut engines = CpuEngine::per_numa_node(PerNumaNodeOptions::default())?;
    /// assert!(!engines.is_empty());
    /// let (_node, engine) = &mut engines[0];
    /// let a = Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0])?;
    /// let b = Tensor::from_vec_col_major(vec![2], vec![3.0_f64, 4.0])?;
    /// let c = engine.add_read(TensorRead::from_tensor(&a), TensorRead::from_tensor(&b))?;
    /// assert_eq!(c.as_slice::<f64>()?, &[4.0, 6.0]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn per_numa_node(
        options: PerNumaNodeOptions,
    ) -> std::result::Result<Vec<(NodeKey, Self)>, PerNumaNodeError> {
        if options.max_threads_per_node == Some(0) {
            return Err(PerNumaNodeError::ZeroThreadsPerNode);
        }

        let topology = options.topology.unwrap_or_else(Topology::detect);
        let allowed_sorted = resolve_allowed_cpus(options.cpus, &topology, calling_thread_mask)?;
        let per_node = classify_cpus_by_node(&topology, &allowed_sorted)?;

        let mut engines = Vec::with_capacity(per_node.len());
        for (node_key, node_cpus) in per_node {
            let width = options
                .max_threads_per_node
                .map_or(node_cpus.len(), |cap| node_cpus.len().min(cap));
            let mut builder = Pool::builder()
                .topology(topology.clone())
                .cpus(&node_cpus)
                .threads(width)
                .proc_bind(&[ProcBind::Close]);
            if let Some(stack_size) = options.stack_size {
                builder = builder.stack_size(stack_size);
            }
            let pool = builder
                .build()
                .map_err(|source| PerNumaNodeError::PoolBuild {
                    node: node_key,
                    source,
                })?;
            let threads = pool.width().get();
            let mut engine =
                Self::from_pinned_pool(pool).ok_or(PerNumaNodeError::TeamReservation {
                    node: node_key,
                    threads,
                })?;
            if let Some(plans) = options.plan_cache.as_ref() {
                engine = engine.with_plan_cache(plans.clone());
            }
            if let Some(policy) = options.batch_policy {
                engine = engine.with_batch_policy(policy);
            }
            engines.push((node_key, engine));
        }
        Ok(engines)
    }
}

/// Resolve and validate the allowed CPU list, returning it sorted ascending
/// without duplicates.
fn resolve_allowed_cpus(
    explicit: Option<Vec<CoreId>>,
    topology: &Topology,
    calling_mask: impl FnOnce() -> AffinityMask,
) -> std::result::Result<Vec<CoreId>, PerNumaNodeError> {
    if let Some(mut cpus) = explicit {
        if cpus.is_empty() {
            return Err(PerNumaNodeError::EmptyCpuSet);
        }
        cpus.sort_unstable();
        if let Some(dup) = cpus.windows(2).find(|pair| pair[0] == pair[1]) {
            return Err(PerNumaNodeError::DuplicateCpu(dup[0]));
        }
        return Ok(cpus);
    }

    match calling_mask() {
        AffinityMask::Known(mask_cpus) => return Ok(mask_cpus),
        AffinityMask::Unreadable => return Err(PerNumaNodeError::AffinityMaskUnavailable),
        AffinityMask::Unsupported => {}
    }

    // No per-thread affinity mask exists on this platform: every CPU the
    // topology lists is allowed, as documented on `PerNumaNodeOptions`.
    let mut all: Vec<CoreId> = topology
        .nodes()
        .flat_map(|(_, cpus)| cpus.iter().copied())
        .collect();
    all.sort_unstable();
    all.dedup();
    if all.is_empty() {
        return Err(PerNumaNodeError::EmptyCpuSet);
    }
    Ok(all)
}

/// Partition `allowed_sorted` (ascending, deduplicated) across `topology.nodes()`,
/// preserving each node's locality CPU order and failing as a whole when any
/// allowed CPU is unclaimed by every node.
fn classify_cpus_by_node(
    topology: &Topology,
    allowed_sorted: &[CoreId],
) -> std::result::Result<Vec<(NodeKey, Vec<CoreId>)>, PerNumaNodeError> {
    let mut claimed = vec![false; allowed_sorted.len()];
    let mut per_node = Vec::new();

    for (node_key, node_cpus) in topology.nodes() {
        let mut kept = Vec::new();
        for &cpu in node_cpus {
            if let Ok(idx) = allowed_sorted.binary_search(&cpu) {
                if !claimed[idx] {
                    claimed[idx] = true;
                    kept.push(cpu);
                }
            }
        }
        if !kept.is_empty() {
            per_node.push((node_key, kept));
        }
    }

    let unclassified: Vec<CoreId> = allowed_sorted
        .iter()
        .zip(claimed)
        .filter_map(|(&cpu, is_claimed)| (!is_claimed).then_some(cpu))
        .collect();
    if !unclassified.is_empty() {
        return Err(PerNumaNodeError::UnclassifiedCpus { cpus: unclassified });
    }
    if per_node.is_empty() {
        return Err(PerNumaNodeError::EmptyCpuSet);
    }
    Ok(per_node)
}

/// The calling thread's affinity mask as seen by [`CpuEngine::per_numa_node`].
#[derive(Debug, Clone, PartialEq, Eq)]
enum AffinityMask {
    /// The mask was read: ascending, deduplicated, non-empty.
    Known(Vec<CoreId>),
    /// The platform has a per-thread mask but it could not be read; the
    /// caller must not substitute a wider CPU set for it.
    Unreadable,
    /// The platform has no per-thread mask to read.
    Unsupported,
}

fn calling_thread_mask() -> AffinityMask {
    if cfg!(target_os = "linux") {
        read_thread_affinity_cpus().map_or(AffinityMask::Unreadable, AffinityMask::Known)
    } else {
        AffinityMask::Unsupported
    }
}

/// Read the calling thread's allowed CPU list from Linux procfs. Returns
/// `None` when procfs is unavailable or `Cpus_allowed_list` is missing,
/// empty or malformed.
///
/// `sched_getaffinity` is not called directly: `tenferro-cpu` takes no `libc`
/// dependency and no `unsafe` FFI for this, and `threadteam` exposes no
/// public accessor for the calling thread's mask. `/proc/thread-self/status`
/// (Linux 3.17+) is the calling thread's own mask. Only when it is missing
/// does this fall back to `/proc/self/status`, which reports the mask of the
/// thread-group leader (the process's main thread), not necessarily the
/// caller's: a caller that narrowed only its own thread's mask on such an old
/// kernel must pass the CPUs with [`PerNumaNodeOptions::with_cpus`].
#[cfg(target_os = "linux")]
fn read_thread_affinity_cpus() -> Option<Vec<CoreId>> {
    let status = std::fs::read_to_string("/proc/thread-self/status")
        .or_else(|_| std::fs::read_to_string("/proc/self/status"))
        .ok()?;
    parse_status_cpus_allowed_list(&status)
}

#[cfg(not(target_os = "linux"))]
fn read_thread_affinity_cpus() -> Option<Vec<CoreId>> {
    None
}

/// Extract and parse `Cpus_allowed_list:` from a Linux `/proc/*/status` file.
#[cfg(any(target_os = "linux", test))]
fn parse_status_cpus_allowed_list(status: &str) -> Option<Vec<CoreId>> {
    let line = status
        .lines()
        .find_map(|line| line.strip_prefix("Cpus_allowed_list:"))?;
    parse_cpulist(line)
}

/// Parse a Linux kernel CPU list (e.g. `"0-3,8,10-11"`) into sorted,
/// deduplicated [`CoreId`]s. Returns `None` on empty or malformed input.
#[cfg(any(target_os = "linux", test))]
fn parse_cpulist(list: &str) -> Option<Vec<CoreId>> {
    let trimmed = list.trim();
    if trimmed.is_empty() {
        return None;
    }
    let mut cpus = Vec::new();
    for piece in trimmed.split(',') {
        let piece = piece.trim();
        if piece.is_empty() {
            return None;
        }
        if let Some((lo_str, hi_str)) = piece.split_once('-') {
            let lo: usize = lo_str.trim().parse().ok()?;
            let hi: usize = hi_str.trim().parse().ok()?;
            if lo > hi {
                return None;
            }
            cpus.extend((lo..=hi).map(CoreId::new));
        } else {
            let id: usize = piece.parse().ok()?;
            cpus.push(CoreId::new(id));
        }
    }
    cpus.sort_unstable();
    cpus.dedup();
    (!cpus.is_empty()).then_some(cpus)
}

#[cfg(test)]
mod tests;
