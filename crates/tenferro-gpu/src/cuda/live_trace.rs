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
}
