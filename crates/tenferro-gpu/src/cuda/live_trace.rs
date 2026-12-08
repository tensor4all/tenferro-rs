//! Per-step live-bytes high-water marks (#2998).
//!
//! The runtime already reports `live_bytes` and the pool's used bytes in
//! [`CudaRuntime::stats`](super::CudaRuntime::stats). What it lacked is the maximum per
//! step: a caller that wants to know which step of a scheme sets the device peak samples
//! `stats().live_bytes` after each step and feeds it here. Nothing runs on the steady
//! path unless a caller does that, so a run without a trace pays nothing.

use std::collections::BTreeMap;

/// Live-bytes high-water marks by step id, plus the global one.
#[doc(hidden)]
#[derive(Debug, Default, Clone)]
pub struct LiveBytesTrace {
    per_step: BTreeMap<u64, usize>,
    peak: Option<(u64, usize)>,
}

impl LiveBytesTrace {
    /// An empty trace.
    pub fn new() -> Self {
        Self::default()
    }

    /// Record that `live_bytes` device bytes were live while step `step` ran.
    pub fn record(&mut self, step: u64, live_bytes: usize) {
        let entry = self.per_step.entry(step).or_insert(0);
        *entry = (*entry).max(live_bytes);
        if self.peak.is_none_or(|(_, bytes)| live_bytes > bytes) {
            self.peak = Some((step, live_bytes));
        }
    }

    /// The highest live bytes seen in `step`.
    pub fn step_peak(&self, step: u64) -> Option<usize> {
        self.per_step.get(&step).copied()
    }

    /// The step that set the overall peak and that peak (the first such step on a tie).
    pub fn peak(&self) -> Option<(u64, usize)> {
        self.peak
    }

    /// The `n` steps with the highest marks, highest first.
    pub fn top(&self, n: usize) -> Vec<(u64, usize)> {
        let mut steps: Vec<(u64, usize)> = self.per_step.iter().map(|(&k, &v)| (k, v)).collect();
        steps.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        steps.truncate(n);
        steps
    }
}

/// The environment variable that switches the library's own per-contraction trace on.
pub(crate) const TRACE_ENV: &str = "TENFERRO_CUDA_LIVE_TRACE";

/// How many of the most recent samples are kept and printed (a bounded ring; the aggregate
/// peak is exact over all samples whatever the ring holds).
pub(crate) const RING_CAPACITY: usize = 1024;

/// Whether a value of [`TRACE_ENV`] switches the trace on: set, non-empty and not `0`.
pub(crate) fn flag_is_on(value: Option<&std::ffi::OsStr>) -> bool {
    value.is_some_and(|v| !v.is_empty() && v != "0")
}

/// Whether the trace is on. The environment is read once per process; every later call is
/// one atomic load.
pub(crate) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| flag_is_on(std::env::var_os(TRACE_ENV).as_deref()))
}

/// One traced contraction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Sample {
    pub(crate) step: u64,
    /// `stats().live_bytes` after the contraction was submitted.
    pub(crate) live_bytes: u64,
    /// `Cutensor::workspace_bytes()` after the contraction.
    pub(crate) workspace_bytes: u64,
    /// The larger of `live_bytes` before and after the contraction.
    pub(crate) step_peak_bytes: u64,
}

/// The per-handle trace: a bounded ring of the last [`RING_CAPACITY`] samples plus an exact
/// running aggregate (sample count, peak step, peak value). It prints itself to stderr when
/// dropped, i.e. when the owning `Cutensor` goes away at engine teardown or process exit.
#[derive(Debug)]
pub(crate) struct StepTrace {
    handle: u64,
    ring: std::collections::VecDeque<Sample>,
    samples: u64,
    peak: Option<Sample>,
}

impl StepTrace {
    /// A trace for the next handle, or `None` when [`TRACE_ENV`] is off.
    pub(crate) fn from_env() -> Option<Box<Self>> {
        enabled().then(|| Box::new(Self::new()))
    }

    fn new() -> Self {
        static HANDLES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        Self {
            handle: HANDLES.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            ring: std::collections::VecDeque::new(),
            samples: 0,
            peak: None,
        }
    }

    /// Record one contraction. Returns `true` when it set a new peak.
    pub(crate) fn record(
        &mut self,
        live_before: u64,
        live_after: u64,
        workspace_bytes: u64,
    ) -> bool {
        let sample = Sample {
            step: self.samples,
            live_bytes: live_after,
            workspace_bytes,
            step_peak_bytes: live_before.max(live_after),
        };
        self.samples += 1;
        if self.ring.len() == RING_CAPACITY {
            self.ring.pop_front();
        }
        self.ring.push_back(sample);
        let new_peak = self
            .peak
            .is_none_or(|p| sample.step_peak_bytes > p.step_peak_bytes);
        if new_peak {
            self.peak = Some(sample);
        }
        new_peak
    }

    /// The sample that set the peak (the first on a tie).
    pub(crate) fn peak(&self) -> Option<Sample> {
        self.peak
    }

    /// Write the report: header, one line per kept sample, the peak, one JSON line.
    pub(crate) fn write_report(&self, w: &mut dyn std::io::Write) -> std::io::Result<()> {
        writeln!(
            w,
            "tenferro-gpu: {TRACE_ENV}=1 cuTENSOR contraction trace, handle {}: {} samples, \
             showing the last {}; step = N-th traced Cutensor::contract call (0-based), not the \
             caller's step number",
            self.handle,
            self.samples,
            self.ring.len()
        )?;
        for s in &self.ring {
            writeln!(
                w,
                "step {} live_bytes {} workspace_bytes {} step_peak_bytes {}",
                s.step, s.live_bytes, s.workspace_bytes, s.step_peak_bytes
            )?;
        }
        match self.peak {
            Some(p) => writeln!(
                w,
                "peak step {} step_peak_bytes {} live_bytes {} workspace_bytes {}",
                p.step, p.step_peak_bytes, p.live_bytes, p.workspace_bytes
            )?,
            None => writeln!(w, "peak none (no contraction ran)")?,
        }
        let (ps, pb, pl, pw) = self.peak.map_or((0, 0, 0, 0), |p| {
            (p.step, p.step_peak_bytes, p.live_bytes, p.workspace_bytes)
        });
        let last_workspace = self.ring.back().map_or(0, |s| s.workspace_bytes);
        writeln!(
            w,
            "{{\"schema\":\"tenferro.cuda-live-bytes.v2\",\"source\":\"library\",\"handle\":{},\
             \"samples\":{},\"recorded\":{},\"peak_step\":{ps},\"peak_live_bytes\":{pb},\
             \"peak_step_live_bytes\":{pl},\"peak_step_workspace_bytes\":{pw},\
             \"workspace_bytes\":{last_workspace}}}",
            self.handle,
            self.samples,
            self.ring.len()
        )
    }
}

impl Drop for StepTrace {
    fn drop(&mut self) {
        // Stderr directly, not `eprintln!`, so a test harness does not capture it. A failed
        // write to a closed stderr is not worth a panic in a destructor.
        let _ = self.write_report(&mut std::io::stderr().lock());
    }
}

#[cfg(test)]
mod tests {
    use super::LiveBytesTrace;

    /// A fake allocator: allocations and frees move a live counter, and the trace samples it
    /// after each step, as a caller would sample `CudaRuntime::stats`.
    struct FakeAllocator {
        live: usize,
    }

    #[test]
    fn the_trace_attributes_the_peak_to_the_step_that_set_it() {
        let gib = 1usize << 30;
        let mut allocator = FakeAllocator { live: 0 };
        let mut trace = LiveBytesTrace::new();
        // step 0: input + output; step 1: the same plus a 4-GiB workspace; step 2: the
        // workspace is still held, the input is freed.
        allocator.live += 8 * gib;
        allocator.live += 8 * gib;
        trace.record(0, allocator.live);
        allocator.live += 4 * gib;
        trace.record(1, allocator.live);
        trace.record(1, allocator.live - gib);
        allocator.live -= 8 * gib;
        trace.record(2, allocator.live);
        assert_eq!(trace.step_peak(0), Some(16 * gib));
        assert_eq!(trace.step_peak(1), Some(20 * gib));
        assert_eq!(trace.step_peak(2), Some(12 * gib));
        assert_eq!(trace.step_peak(3), None);
        assert_eq!(trace.peak(), Some((1, 20 * gib)));
        assert_eq!(trace.top(2), vec![(1, 20 * gib), (0, 16 * gib)]);
    }

    #[test]
    fn an_empty_trace_has_no_peak() {
        let trace = LiveBytesTrace::new();
        assert_eq!(trace.peak(), None);
        assert!(trace.top(3).is_empty());
    }

    use super::{flag_is_on, StepTrace, RING_CAPACITY};
    use std::ffi::OsStr;

    #[test]
    fn the_flag_is_on_for_a_set_non_empty_non_zero_value() {
        assert!(!flag_is_on(None));
        assert!(!flag_is_on(Some(OsStr::new(""))));
        assert!(!flag_is_on(Some(OsStr::new("0"))));
        assert!(flag_is_on(Some(OsStr::new("1"))));
        assert!(flag_is_on(Some(OsStr::new("true"))));
    }

    #[test]
    fn the_step_trace_keeps_an_exact_peak_and_a_bounded_ring() {
        let mut trace = StepTrace::new();
        assert!(trace.record(10, 20, 5)); // step 0: peak 20
        assert!(trace.record(30, 25, 5)); // step 1: before 30 > 20, peak 30
        assert!(!trace.record(30, 30, 5)); // step 2: tie, first stays
        assert_eq!(
            trace.peak().map(|p| (p.step, p.step_peak_bytes)),
            Some((1, 30))
        );
        for _ in 0..(2 * RING_CAPACITY) {
            trace.record(1, 1, 5);
        }
        assert_eq!(trace.ring.len(), RING_CAPACITY);
        assert_eq!(trace.samples, 3 + 2 * RING_CAPACITY as u64);
        // The peak survives although step 1 left the ring.
        assert_eq!(trace.peak().map(|p| p.step), Some(1));
        assert_eq!(
            trace.ring.front().map(|s| s.step),
            Some(3 + RING_CAPACITY as u64)
        );
        // Keep `Drop` from printing the full ring into the test output.
        std::mem::forget(trace);
    }

    /// Built from a fake byte source, the report has exactly this shape.
    fn fake_report() -> String {
        let mut trace = StepTrace::new();
        trace.record(100, 160, 40); // step 0
        trace.record(160, 200, 40); // step 1: peak
        trace.record(200, 120, 40); // step 2
        let mut bytes = Vec::new();
        trace.write_report(&mut bytes).unwrap();
        // Keep `Drop` from also printing for this unit test's trace.
        std::mem::forget(trace);
        String::from_utf8(bytes).unwrap()
    }

    #[test]
    fn the_report_names_the_variable_lists_each_step_and_ends_in_one_json_line() {
        let report = fake_report();
        let lines: Vec<&str> = report.lines().collect();
        assert_eq!(lines.len(), 1 + 3 + 1 + 1, "{report}");
        assert!(lines[0].starts_with(
            "tenferro-gpu: TENFERRO_CUDA_LIVE_TRACE=1 cuTENSOR contraction trace, handle "
        ));
        assert!(lines[0].contains(": 3 samples, showing the last 3;"));
        assert_eq!(
            lines[1],
            "step 0 live_bytes 160 workspace_bytes 40 step_peak_bytes 160"
        );
        assert_eq!(
            lines[2],
            "step 1 live_bytes 200 workspace_bytes 40 step_peak_bytes 200"
        );
        assert_eq!(
            lines[3],
            "step 2 live_bytes 120 workspace_bytes 40 step_peak_bytes 200"
        );
        assert_eq!(
            lines[4],
            "peak step 1 step_peak_bytes 200 live_bytes 200 workspace_bytes 40"
        );
        assert!(lines[5].starts_with(
            "{\"schema\":\"tenferro.cuda-live-bytes.v2\",\"source\":\"library\",\"handle\":"
        ));
        assert!(lines[5].ends_with(
            "\"samples\":3,\"recorded\":3,\"peak_step\":1,\"peak_live_bytes\":200,\
             \"peak_step_live_bytes\":200,\"peak_step_workspace_bytes\":40,\"workspace_bytes\":40}"
        ));
    }

    const CHILD: &str = "TENFERRO_LIVE_TRACE_TEST_CHILD";

    /// Run only as the child of the two tests below: record a few fake steps on a trace built
    /// from the environment, print whether the trace exists, and let the process end.
    #[test]
    fn child_process_body() {
        if std::env::var_os(CHILD).is_none() {
            return;
        }
        match StepTrace::from_env() {
            Some(mut trace) => {
                trace.record(100, 160, 40);
                trace.record(160, 200, 40);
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
                "cuda::live_trace::tests::child_process_body",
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
            .skip_while(|l| !l.starts_with("tenferro-gpu: TENFERRO_CUDA_LIVE_TRACE=1"))
            .collect();
        assert_eq!(lines.len(), 1 + 2 + 1 + 1, "{stderr}");
        assert!(lines[0].contains(": 2 samples, showing the last 2;"));
        assert_eq!(
            lines[1],
            "step 0 live_bytes 160 workspace_bytes 40 step_peak_bytes 160"
        );
        assert_eq!(
            lines[2],
            "step 1 live_bytes 200 workspace_bytes 40 step_peak_bytes 200"
        );
        assert_eq!(
            lines[3],
            "peak step 1 step_peak_bytes 200 live_bytes 200 workspace_bytes 40"
        );
        assert!(lines[4].starts_with("{\"schema\":\"tenferro.cuda-live-bytes.v2\""));
        println!("{stderr}");
    }

    #[test]
    fn with_the_variable_unset_or_zero_a_process_prints_nothing() {
        for value in [None, Some("0")] {
            let stderr = run_child(value);
            assert!(stderr.contains("CHILD trace off"), "{stderr}");
            assert!(!stderr.contains("tenferro-gpu:"), "{stderr}");
            assert!(!stderr.contains("tenferro.cuda-live-bytes"), "{stderr}");
        }
    }
}
