//! Per-step device-pool accounting (#2998).
//!
//! The owner's A100 run on #2998 reports that live bytes do not grow across repeated
//! runs while the whole-device peak does (34 GB to 43 GB over three runs). This module
//! records, per contraction, what the device's memory pool holds and what the device
//! still has, so a run can show which step moved the device and by how much. It is
//! measurement only: nothing here changes how the pool allocates, reuses or releases.
//!
//! **What the active allocator exposes.** [`CudaRuntime::stats`](super::CudaRuntime::stats)
//! reports two counters, `pool_reserved_bytes` and `pool_used_bytes`, whose source depends on
//! the runtime's allocator:
//!
//! - Under the default `vmm` allocator (#3030), they come from
//!   `t4a_cuda_runtime::CachingAllocator`'s `(allocated_bytes, reserved_bytes)` via
//!   `DeviceAllocator::usage()` (matching `CachingAllocator::stats()`).
//! - Under `TENFERRO_CUDA_ALLOCATOR=pool` (`t4a-cuda-runtime`'s `CUmemoryPool`, or on a device
//!   without VMM support), they are the driver attributes `CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT`
//!   and `CU_MEMPOOL_ATTR_USED_MEM_CURRENT`.
//!
//! In both modes the allocator's idle reserved bytes are their difference; that is the
//! `free_bytes` column below.
//!
//! **What this trace does not expose.** Under `TENFERRO_CUDA_ALLOCATOR=pool` (`CUmemoryPool`),
//! `CUmemPool_attribute` has no block count and no largest free block: the driver reports
//! used and reserved mem (current and high water), the release threshold and the two reuse
//! flags, and nothing about the blocks inside the pool. Under the default `vmm` allocator,
//! the per-step trace reads only `(allocated_bytes, reserved_bytes)` through
//! `Runtime::stats()` / `DeviceAllocator::usage()` and emits the same schema fields (extra
//! `CachingAllocator::stats()` counters are printed only in the teardown summary line). So
//! this trace reports neither a block count nor a largest free block in its per-step output,
//! and says so in its own header and JSON line rather than printing a number it cannot read.
//! The observable that answers the same question from outside the allocator is
//! `device_free_bytes` (`cuMemGetInfo`): a step that reserves more of the device while
//! `free_bytes` was already large enough is visible as `reserved_delta_bytes > 0` next to a
//! non-zero `free_bytes`.
//!
//! Off by default: with `TENFERRO_CUDA_POOL_TRACE` unset the handle carries no trace and
//! [`Cutensor::contract`](super::Cutensor::contract) pays one `is_none()` branch. With it
//! on, the trace samples twice per contraction (before and after) and writes a report to
//! stderr when the handle is dropped: one line per step, three summary lines, and one
//! machine-readable JSON line with a versioned schema.

use std::collections::VecDeque;

use super::CudaRuntime;

/// The environment variable that switches the device-pool trace on.
pub(crate) const TRACE_ENV: &str = "TENFERRO_CUDA_POOL_TRACE";

/// How many of the most recent samples are kept and printed. The aggregates (peak
/// reserved, largest growth, worst free ratio) are exact over all samples whatever the
/// ring holds.
pub(crate) const RING_CAPACITY: usize = 1024;

/// The versioned schema of the report's JSON line.
pub(crate) const SCHEMA: &str = "tenferro.cuda-pool-trace.v1";

/// Whether the trace is on. The environment is read once per process; every later call
/// is one atomic load.
pub(crate) fn enabled() -> bool {
    static POOL_ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    super::trace_flag::enabled_for(&POOL_ON, TRACE_ENV)
}

/// The pool and device counters one sample reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Counters {
    /// Device memory the active allocator has reserved from the driver
    /// (`RESERVED_MEM_CURRENT` for `CUmemoryPool`, `CachingAllocator::usage().1` for `vmm`).
    pub(crate) reserved_bytes: u64,
    /// Device memory the active allocator currently has in use
    /// (`USED_MEM_CURRENT` for `CUmemoryPool`, `CachingAllocator::usage().0` for `vmm`).
    pub(crate) used_bytes: u64,
    /// Device memory free across the whole device (`cuMemGetInfo`), `None` when the
    /// driver call failed.
    pub(crate) device_free_bytes: Option<u64>,
    /// The device's total memory (`cuMemGetInfo`), `None` when the driver call failed.
    pub(crate) device_total_bytes: Option<u64>,
}

/// Read the pool's counters and the device's free and total memory.
///
/// Called around each contraction when the trace is on, and once per contraction plan build to
/// bound its workspace (`cutensor::workspace::available_bytes`). `free_bytes` is derived: the
/// pool's idle reserved memory is `reserved_bytes - used_bytes`, saturated at zero.
pub(crate) fn counters(runtime: &CudaRuntime) -> crate::Result<Counters> {
    let stats = runtime.stats()?;
    let device = device_memory(runtime);
    Ok(Counters {
        reserved_bytes: stats.pool_reserved_bytes,
        used_bytes: stats.pool_used_bytes,
        device_free_bytes: device.map(|(free, _)| free),
        device_total_bytes: device.map(|(_, total)| total),
    })
}

/// `cuMemGetInfo` on the runtime's device, with the runtime's context current.
///
/// A failed query is `None`, not an error: the trace must not fail or perturb a
/// contraction it is only observing, and every other counter stays readable.
fn device_memory(runtime: &CudaRuntime) -> Option<(u64, u64)> {
    runtime
        .with_current_context("cuda pool trace", || {
            let (mut free, mut total) = (0usize, 0usize);
            // SAFETY: the driver writes two `size_t` out-parameters through these
            // pointers; the runtime's context is current inside this closure and neither
            // address outlives it.
            let status = unsafe { cudarc::driver::sys::cuMemGetInfo_v2(&mut free, &mut total) };
            (status == cudarc::driver::sys::CUresult::CUDA_SUCCESS)
                .then_some((free as u64, total as u64))
        })
        .ok()
        .flatten()
}

/// One traced contraction: the pool's counters after it, and how the pool moved.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Sample {
    pub(crate) step: u64,
    pub(crate) reserved_bytes: u64,
    pub(crate) used_bytes: u64,
    /// `reserved_bytes - used_bytes`: the pool's idle reserved memory.
    pub(crate) free_bytes: u64,
    /// Reserved bytes this step added (negative when the step handed memory back).
    pub(crate) reserved_delta_bytes: i64,
    pub(crate) device_free_bytes: Option<u64>,
}

/// The per-handle trace: a bounded ring of recent samples plus exact aggregates. It
/// prints itself to stderr when dropped, i.e. when the owning `Cutensor` goes away at
/// engine teardown or process exit.
#[derive(Debug)]
pub(crate) struct PoolTrace {
    handle: u64,
    ring: VecDeque<Sample>,
    samples: u64,
    /// The sample with the most reserved bytes (the first on a tie).
    peak_reserved: Option<Sample>,
    /// The step that added the most reserved bytes: (step, bytes added, reserved after).
    max_growth: Option<(u64, u64, u64)>,
    /// The step with the smallest free/reserved ratio, i.e. the least idle slack:
    /// (step, free bytes, reserved bytes).
    worst_free_ratio: Option<(u64, u64, u64)>,
    /// The most recent sample, for the JSON summary.
    last: Option<Sample>,
    /// The device's total memory, from the most recent sample that could read it.
    device_total_bytes: Option<u64>,
}

impl PoolTrace {
    /// A trace for the next handle; callers gate it on [`enabled`].
    pub(crate) fn new() -> Self {
        static HANDLES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        Self {
            handle: HANDLES.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            ring: VecDeque::new(),
            samples: 0,
            peak_reserved: None,
            max_growth: None,
            worst_free_ratio: None,
            last: None,
            device_total_bytes: None,
        }
    }

    /// Record one contraction. `before` is the sample taken before it, `after` the one
    /// taken after. Returns `true` when the step set a new reserved peak.
    pub(crate) fn record(&mut self, before: &Counters, after: &Counters) -> bool {
        let sample = Sample {
            step: self.samples,
            reserved_bytes: after.reserved_bytes,
            used_bytes: after.used_bytes,
            free_bytes: after.reserved_bytes.saturating_sub(after.used_bytes),
            reserved_delta_bytes: after.reserved_bytes as i64 - before.reserved_bytes as i64,
            device_free_bytes: after.device_free_bytes,
        };
        self.samples += 1;
        if self.ring.len() == RING_CAPACITY {
            self.ring.pop_front();
        }
        self.ring.push_back(sample);
        self.last = Some(sample);
        self.device_total_bytes = after.device_total_bytes.or(self.device_total_bytes);
        let new_peak = self
            .peak_reserved
            .is_none_or(|p| sample.reserved_bytes > p.reserved_bytes);
        if new_peak {
            self.peak_reserved = Some(sample);
        }
        if sample.reserved_delta_bytes > 0
            && self
                .max_growth
                .is_none_or(|(_, bytes, _)| (sample.reserved_delta_bytes as u64) > bytes)
        {
            self.max_growth = Some((
                sample.step,
                sample.reserved_delta_bytes as u64,
                sample.reserved_bytes,
            ));
        }
        // The ratio is only defined once the pool has reserved something; a step at zero
        // reserved bytes says nothing about idle slack either way.
        if let Some(basis_points) = free_basis_points(sample.free_bytes, sample.reserved_bytes) {
            let worst = self
                .worst_free_ratio
                .and_then(|(_, free, reserved)| free_basis_points(free, reserved));
            if worst.is_none_or(|current| basis_points < current) {
                self.worst_free_ratio =
                    Some((sample.step, sample.free_bytes, sample.reserved_bytes));
            }
        }
        new_peak
    }

    /// The sample with the most reserved bytes (the first on a tie).
    pub(crate) fn peak_reserved(&self) -> Option<Sample> {
        self.peak_reserved
    }

    /// Write the report: header, the two notes, one line per kept sample, three summary
    /// lines, one JSON line.
    pub(crate) fn write_report(&self, w: &mut dyn std::io::Write) -> std::io::Result<()> {
        writeln!(
            w,
            "tenferro-gpu: {TRACE_ENV}=1 device-pool trace, handle {}: {} samples, showing the \
             last {}; step = N-th traced Cutensor::contract call (0-based), not the caller's \
             step number",
            self.handle,
            self.samples,
            self.ring.len()
        )?;
        writeln!(
            w,
            "note: free_bytes = reserved_bytes - used_bytes (the pool's idle reserved memory); \
             the CUDA memory-pool API reports no block count and no largest free block, so \
             neither is reported"
        )?;
        for s in &self.ring {
            write!(
                w,
                "step {} reserved_bytes {} used_bytes {} free_bytes {} reserved_delta_bytes {} \
                 device_free_bytes ",
                s.step, s.reserved_bytes, s.used_bytes, s.free_bytes, s.reserved_delta_bytes
            )?;
            write_optional_u64(w, s.device_free_bytes)?;
            writeln!(w)?;
        }
        match self.peak_reserved {
            Some(p) => writeln!(
                w,
                "peak_reserved step {} reserved_bytes {} used_bytes {} free_bytes {}",
                p.step, p.reserved_bytes, p.used_bytes, p.free_bytes
            )?,
            None => writeln!(w, "peak_reserved none (no contraction ran)")?,
        }
        match self.max_growth {
            Some((step, bytes, reserved)) => writeln!(
                w,
                "max_reserved_growth step {step} reserved_delta_bytes {bytes} \
                 reserved_bytes {reserved}"
            )?,
            None => writeln!(w, "max_reserved_growth none (no contraction ran)")?,
        }
        match self.worst_free_ratio {
            Some((step, free, reserved)) => writeln!(
                w,
                "worst_free_ratio step {step} free_bytes {free} reserved_bytes {reserved} \
                 free_ratio_bp {}",
                free * 10_000 / reserved
            )?,
            None => writeln!(w, "worst_free_ratio none (no contraction ran)")?,
        }
        let (peak_step, peak_reserved) = self
            .peak_reserved
            .map_or((0, 0), |p| (p.step, p.reserved_bytes));
        let (peak_used, peak_free) = self
            .peak_reserved
            .map_or((0, 0), |p| (p.used_bytes, p.free_bytes));
        let (growth_step, growth_bytes) = self.max_growth.map_or((0, 0), |(s, b, _)| (s, b));
        let (worst_step, worst_free, worst_reserved) = self.worst_free_ratio.unwrap_or((0, 0, 0));
        let worst_bp = free_basis_points(worst_free, worst_reserved).unwrap_or(0);
        let (last_reserved, last_used, last_free) = self.last.map_or((0, 0, 0), |s| {
            (s.reserved_bytes, s.used_bytes, s.free_bytes)
        });
        writeln!(
            w,
            "{{\"schema\":\"{SCHEMA}\",\"source\":\"library\",\"handle\":{},\
             \"samples\":{},\"recorded\":{},\"free_block_accounting\":\"unavailable\",\
             \"peak_reserved_step\":{peak_step},\"peak_reserved_bytes\":{peak_reserved},\
             \"peak_reserved_used_bytes\":{peak_used},\"peak_reserved_free_bytes\":{peak_free},\
             \"max_growth_step\":{growth_step},\"max_growth_bytes\":{growth_bytes},\
             \"worst_free_ratio_step\":{worst_step},\"worst_free_ratio_free_bytes\":{worst_free},\
             \"worst_free_ratio_reserved_bytes\":{worst_reserved},\
             \"worst_free_ratio_bp\":{worst_bp},\
             \"last_reserved_bytes\":{last_reserved},\"last_used_bytes\":{last_used},\
             \"last_free_bytes\":{last_free},\"device_free_bytes\":{},\
             \"device_total_bytes\":{}}}",
            self.handle,
            self.samples,
            self.ring.len(),
            json_optional_u64(self.last.and_then(|s| s.device_free_bytes)),
            json_optional_u64(self.device_total_bytes)
        )
    }
}

/// `free_bytes` as a share of `reserved_bytes` in basis points, or `None` when nothing
/// is reserved (the share of zero is undefined).
fn free_basis_points(free_bytes: u64, reserved_bytes: u64) -> Option<u64> {
    let scaled = u128::from(free_bytes) * 10_000;
    let basis_points = scaled.checked_div(u128::from(reserved_bytes))?;
    u64::try_from(basis_points).ok()
}

/// `value`, or `n/a` when the driver did not report it.
fn write_optional_u64(w: &mut dyn std::io::Write, value: Option<u64>) -> std::io::Result<()> {
    match value {
        Some(value) => write!(w, "{value}"),
        None => write!(w, "n/a"),
    }
}

/// `value` as a JSON number, or `null` when the driver did not report it.
fn json_optional_u64(value: Option<u64>) -> String {
    value.map_or_else(|| "null".to_owned(), |value| value.to_string())
}

impl Drop for PoolTrace {
    fn drop(&mut self) {
        // Stderr directly, not `eprintln!`, so a test harness does not capture it. A
        // failed write to a closed stderr is not worth a panic in a destructor.
        let _ = self.write_report(&mut std::io::stderr().lock());
    }
}

#[cfg(test)]
mod tests {
    use super::{Counters, PoolTrace, RING_CAPACITY};

    /// A fake pool: reservations move device memory into the pool, allocations move it
    /// from the pool's idle bytes to its used ones, and frees give it back to the pool.
    /// The trace samples it before and after each step, as a caller would sample
    /// `CudaRuntime::stats` and `cuMemGetInfo`.
    struct FakePool {
        reserved: u64,
        used: u64,
        device_free: u64,
        total: u64,
    }

    impl FakePool {
        fn new(device_free: u64) -> Self {
            Self {
                reserved: 0,
                used: 0,
                device_free,
                total: device_free,
            }
        }

        fn counters(&self) -> Counters {
            Counters {
                reserved_bytes: self.reserved,
                used_bytes: self.used,
                device_free_bytes: Some(self.device_free),
                device_total_bytes: Some(self.total),
            }
        }

        /// The pool takes `bytes` from the device.
        fn reserve(&mut self, bytes: u64) {
            self.reserved += bytes;
            self.device_free -= bytes;
        }

        /// An allocation is served from the pool's idle bytes.
        fn alloc(&mut self, bytes: u64) {
            self.used += bytes;
        }

        /// A free returns bytes to the pool's idle set, not to the device.
        fn free(&mut self, bytes: u64) {
            self.used -= bytes;
        }
    }

    /// One run of the fake pool through four steps whose peak reserved bytes, largest
    /// reservation and least idle slack all land on different steps.
    fn four_steps() -> PoolTrace {
        let mut pool = FakePool::new(1000);
        let mut trace = PoolTrace::new();
        // step 0: reserve 100, of which 90 is allocated -> idle 10.
        let before = pool.counters();
        pool.reserve(100);
        pool.alloc(90);
        assert!(trace.record(&before, &pool.counters()));
        // step 1: everything is freed, nothing is reserved -> idle 100, no growth.
        let before = pool.counters();
        pool.free(90);
        assert!(!trace.record(&before, &pool.counters()));
        // step 2: reserve 40 more, of which 120 is allocated -> idle 20, the peak.
        let before = pool.counters();
        pool.reserve(40);
        pool.alloc(120);
        assert!(trace.record(&before, &pool.counters()));
        // step 3: 100 freed -> idle 120.
        let before = pool.counters();
        pool.free(100);
        assert!(!trace.record(&before, &pool.counters()));
        trace
    }

    #[test]
    fn every_step_records_the_pools_reserved_used_and_free_bytes_exactly() {
        let trace = four_steps();
        let steps: Vec<(u64, u64, u64, u64, i64)> = trace
            .ring
            .iter()
            .map(|s| {
                (
                    s.step,
                    s.reserved_bytes,
                    s.used_bytes,
                    s.free_bytes,
                    s.reserved_delta_bytes,
                )
            })
            .collect();
        assert_eq!(
            steps,
            vec![
                (0, 100, 90, 10, 100),
                (1, 100, 0, 100, 0),
                (2, 140, 120, 20, 40),
                (3, 140, 20, 120, 0),
            ]
        );
        // The device free bytes are the pool's reservations taken out of it.
        let device_free: Vec<Option<u64>> =
            trace.ring.iter().map(|s| s.device_free_bytes).collect();
        assert_eq!(
            device_free,
            vec![Some(900), Some(900), Some(860), Some(860)]
        );
        // Keep `Drop` from printing the report into the test output.
        std::mem::forget(trace);
    }

    #[test]
    fn the_reserved_peak_the_largest_growth_and_the_worst_ratio_keep_their_own_steps() {
        let trace = four_steps();
        assert_eq!(
            trace.peak_reserved().map(|p| (p.step, p.reserved_bytes)),
            Some((2, 140))
        );
        assert_eq!(trace.max_growth, Some((0, 100, 100)));
        // 10 of 100 = 1000 basis points, the least idle slack of the four steps.
        assert_eq!(trace.worst_free_ratio, Some((0, 10, 100)));
        std::mem::forget(trace);
    }

    #[test]
    fn an_empty_trace_has_no_peak_and_says_so() {
        let trace = PoolTrace::new();
        assert_eq!(trace.peak_reserved(), None);
        let mut bytes = Vec::new();
        trace.write_report(&mut bytes).unwrap();
        std::mem::forget(trace);
        let report = String::from_utf8(bytes).unwrap();
        assert!(
            report.contains("peak_reserved none (no contraction ran)"),
            "{report}"
        );
        assert!(report.contains("max_reserved_growth none"), "{report}");
        assert!(report.contains("worst_free_ratio none"), "{report}");
        assert!(report.contains("\"samples\":0,\"recorded\":0"), "{report}");
        // A step before the pool reserved anything has no ratio to speak of.
        assert!(report.contains("\"worst_free_ratio_step\":0"), "{report}");
        assert!(report.contains("\"device_free_bytes\":null"), "{report}");
    }

    #[test]
    fn the_trace_keeps_an_exact_peak_and_a_bounded_ring() {
        let mut pool = FakePool::new(1 << 40);
        let mut trace = PoolTrace::new();
        let before = pool.counters();
        pool.reserve(1 << 30);
        assert!(trace.record(&before, &pool.counters()));
        let steady = pool.counters();
        for _ in 0..(2 * RING_CAPACITY) {
            assert!(!trace.record(&steady, &steady));
        }
        assert_eq!(trace.ring.len(), RING_CAPACITY);
        assert_eq!(trace.samples, 1 + 2 * RING_CAPACITY as u64);
        // The peak survives although step 0 left the ring.
        assert_eq!(
            trace.peak_reserved().map(|p| (p.step, p.reserved_bytes)),
            Some((0, 1 << 30))
        );
        assert_eq!(
            trace.ring.front().map(|s| s.step),
            Some(1 + RING_CAPACITY as u64)
        );
        // Keep `Drop` from printing the whole ring into the test output.
        std::mem::forget(trace);
    }

    #[test]
    fn a_step_that_hands_memory_back_reports_a_negative_delta() {
        let mut pool = FakePool::new(1000);
        let mut trace = PoolTrace::new();
        let before = pool.counters();
        pool.reserve(400);
        trace.record(&before, &pool.counters());
        // The driver returns 250 idle bytes to the device.
        let before = pool.counters();
        pool.reserved -= 250;
        pool.device_free += 250;
        trace.record(&before, &pool.counters());
        let deltas: Vec<i64> = trace.ring.iter().map(|s| s.reserved_delta_bytes).collect();
        assert_eq!(deltas, vec![400, -250]);
        // A give-back is not a growth, so the growth step stays the first one.
        assert_eq!(trace.max_growth, Some((0, 400, 400)));
        std::mem::forget(trace);
    }

    /// Built from the fake pool, the report has exactly this shape.
    fn fake_report() -> String {
        let trace = four_steps();
        let mut bytes = Vec::new();
        trace.write_report(&mut bytes).unwrap();
        std::mem::forget(trace);
        String::from_utf8(bytes).unwrap()
    }

    #[test]
    fn the_report_names_the_variable_lists_each_step_and_ends_in_one_json_line() {
        let report = fake_report();
        let lines: Vec<&str> = report.lines().collect();
        assert_eq!(lines.len(), 1 + 1 + 4 + 3 + 1, "{report}");
        assert!(lines[0]
            .starts_with("tenferro-gpu: TENFERRO_CUDA_POOL_TRACE=1 device-pool trace, handle "));
        assert!(
            lines[0].contains(": 4 samples, showing the last 4;"),
            "{report}"
        );
        assert!(lines[1].starts_with("note: free_bytes = reserved_bytes - used_bytes"));
        assert!(
            lines[1].contains(
                "reports no block count and no largest free block, so neither is reported"
            ),
            "{report}"
        );
        assert_eq!(
            lines[2],
            "step 0 reserved_bytes 100 used_bytes 90 free_bytes 10 reserved_delta_bytes 100 \
             device_free_bytes 900"
        );
        assert_eq!(
            lines[3],
            "step 1 reserved_bytes 100 used_bytes 0 free_bytes 100 reserved_delta_bytes 0 \
             device_free_bytes 900"
        );
        assert_eq!(
            lines[4],
            "step 2 reserved_bytes 140 used_bytes 120 free_bytes 20 reserved_delta_bytes 40 \
             device_free_bytes 860"
        );
        assert_eq!(
            lines[5],
            "step 3 reserved_bytes 140 used_bytes 20 free_bytes 120 reserved_delta_bytes 0 \
             device_free_bytes 860"
        );
        assert_eq!(
            lines[6],
            "peak_reserved step 2 reserved_bytes 140 used_bytes 120 free_bytes 20"
        );
        assert_eq!(
            lines[7],
            "max_reserved_growth step 0 reserved_delta_bytes 100 reserved_bytes 100"
        );
        assert_eq!(
            lines[8],
            "worst_free_ratio step 0 free_bytes 10 reserved_bytes 100 free_ratio_bp 1000"
        );
        // The handle number counts the traces this process opened, so it is not fixed.
        assert!(
            lines[9]
                .starts_with("{\"schema\":\"tenferro.cuda-pool-trace.v1\",\"source\":\"library\","),
            "{report}"
        );
        assert!(
            lines[9].ends_with(
                "\"samples\":4,\"recorded\":4,\"free_block_accounting\":\"unavailable\",\
                 \"peak_reserved_step\":2,\"peak_reserved_bytes\":140,\
                 \"peak_reserved_used_bytes\":120,\"peak_reserved_free_bytes\":20,\
                 \"max_growth_step\":0,\"max_growth_bytes\":100,\"worst_free_ratio_step\":0,\
                 \"worst_free_ratio_free_bytes\":10,\"worst_free_ratio_reserved_bytes\":100,\
                 \"worst_free_ratio_bp\":1000,\"last_reserved_bytes\":140,\"last_used_bytes\":20,\
                 \"last_free_bytes\":120,\"device_free_bytes\":860,\"device_total_bytes\":1000}"
            ),
            "{report}"
        );
    }

    #[test]
    fn an_unreadable_device_memory_shows_as_not_available_rather_than_a_number() {
        let mut trace = PoolTrace::new();
        let unreadable = Counters {
            reserved_bytes: 512,
            used_bytes: 256,
            device_free_bytes: None,
            device_total_bytes: None,
        };
        trace.record(&unreadable, &unreadable);
        let mut bytes = Vec::new();
        trace.write_report(&mut bytes).unwrap();
        std::mem::forget(trace);
        let report = String::from_utf8(bytes).unwrap();
        assert!(
            report.contains("free_bytes 256 reserved_delta_bytes 0 device_free_bytes n/a"),
            "{report}"
        );
        assert!(report.contains("\"device_free_bytes\":null"), "{report}");
        assert!(report.contains("\"device_total_bytes\":null"), "{report}");
    }

    const CHILD: &str = "TENFERRO_POOL_TRACE_TEST_CHILD";

    /// Run only as the child of the two tests below: record a few fake steps on a trace
    /// built from the environment, print whether the trace exists, and let the process end.
    #[test]
    fn child_process_body() {
        if std::env::var_os(CHILD).is_none() {
            return;
        }
        let sample = Counters {
            reserved_bytes: 100,
            used_bytes: 90,
            device_free_bytes: Some(900),
            device_total_bytes: Some(1000),
        };
        match super::enabled().then(|| Box::new(PoolTrace::new())) {
            Some(mut trace) => {
                trace.record(&sample, &sample);
                eprintln!("CHILD trace on");
                // `trace` drops at the end of this arm: the report goes to the real stderr.
            }
            None => eprintln!("CHILD trace off"),
        }
    }

    fn run_child(env: Option<&str>) -> String {
        let mut command = std::process::Command::new(std::env::current_exe().unwrap());
        command
            .args([
                "--exact",
                "cuda::pool_trace::tests::child_process_body",
                "--nocapture",
                "--test-threads=1",
            ])
            .env(CHILD, "1")
            .env_remove(super::TRACE_ENV);
        if let Some(value) = env {
            command.env(super::TRACE_ENV, value);
        }
        let output = command.output().expect("spawn the test binary");
        assert!(output.status.success(), "{output:?}");
        String::from_utf8(output.stderr).unwrap()
    }

    #[test]
    fn with_the_variable_set_a_process_prints_the_trace_to_stderr_at_exit() {
        let stderr = run_child(Some("1"));
        assert!(stderr.contains("CHILD trace on"), "{stderr}");
        let lines: Vec<&str> = stderr
            .lines()
            .skip_while(|l| !l.starts_with("tenferro-gpu: TENFERRO_CUDA_POOL_TRACE=1"))
            .collect();
        assert_eq!(lines.len(), 1 + 1 + 1 + 3 + 1, "{stderr}");
        assert_eq!(
            lines[2],
            "step 0 reserved_bytes 100 used_bytes 90 free_bytes 10 reserved_delta_bytes 0 \
             device_free_bytes 900"
        );
        assert_eq!(
            lines[3],
            "peak_reserved step 0 reserved_bytes 100 used_bytes 90 free_bytes 10"
        );
        assert!(lines[6].starts_with("{\"schema\":\"tenferro.cuda-pool-trace.v1\""));
        println!("{stderr}");
    }

    #[test]
    fn with_the_variable_unset_or_zero_a_process_prints_nothing() {
        for value in [None, Some("0")] {
            let stderr = run_child(value);
            assert!(stderr.contains("CHILD trace off"), "{stderr}");
            assert!(!stderr.contains("tenferro-gpu:"), "{stderr}");
            assert!(!stderr.contains("tenferro.cuda-pool-trace"), "{stderr}");
        }
    }
}
