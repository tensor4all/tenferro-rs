//! Failures that a healthy device does not produce, for tests (feature
//! `test-hooks`).

use std::{
    fmt,
    panic::{catch_unwind, resume_unwind, AssertUnwindSafe},
    sync::Arc,
};

use t4a_cuda_runtime as rt;

use super::{memory::Buffer, retire::Retirement, Cuda};

/// The armed failures of one engine.
#[derive(Default)]
pub(super) struct Faults {
    proofs: usize,
    cause: String,
    /// Host bytes that a share of a stream plan is charged with, instead of its
    /// size.
    pub(super) plan_charge: Option<usize>,
}

impl Faults {
    /// The failure that takes the place of the next proof of completion.
    pub(super) fn proof(&mut self) -> Option<rt::Error> {
        self.proofs = self.proofs.checked_sub(1)?;
        let detail = self.cause.clone();
        Some(rt::Error::Async { detail })
    }
}

/// Reads the quarantine of an engine, also while the engine is broken and
/// refuses every call.
///
/// # Examples
///
/// ```
/// use tenferro_gpu::cuda::one_route::QuarantineWatch;
/// fn is_empty(watch: &QuarantineWatch) -> bool { watch.read() == (0, 0) }
/// ```
pub struct QuarantineWatch(Arc<Retirement<Buffer>>);

impl QuarantineWatch {
    /// Number and device bytes of the allocations in quarantine, as
    /// [`DeviceStats::quarantined_allocations`](super::DeviceStats::quarantined_allocations)
    /// counts them.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_gpu::cuda::one_route::QuarantineWatch;
    /// fn bytes(watch: &QuarantineWatch) -> usize { watch.read().1 }
    /// ```
    pub fn read(&self) -> (usize, usize) {
        self.0.quarantined()
    }

    /// Plans of [`Cuda::stream_plan`] that are not destroyed. While the engine
    /// is broken none of them is used.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_gpu::cuda::one_route::QuarantineWatch;
    /// fn is_empty(watch: &QuarantineWatch) -> bool { watch.plans() == 0 }
    /// ```
    pub fn plans(&self) -> usize {
        self.0.plans()
    }
}

impl fmt::Debug for QuarantineWatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("QuarantineWatch")
            .field(&self.read())
            .finish()
    }
}

impl Cuda {
    /// Makes the next `times` checks for completion fail with `cause`, without
    /// a look at the stream. The runtime stays healthy.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::engine::Execution;
    /// use tenferro_gpu::cuda::one_route::Cuda;
    /// fn lose_an_event(e: &mut Execution<'_>) {
    ///     if let Some(cuda) = e.device_mut::<Cuda>() {
    ///         cuda.fail_next_proofs(1, "event is lost");
    ///     }
    /// }
    /// ```
    pub fn fail_next_proofs(&mut self, times: usize, cause: &str) {
        self.faults.proofs = times;
        self.faults.cause = cause.into();
    }

    /// Charges every share of a [`StreamPlan`](super::StreamPlan) that a
    /// submission keeps with `bytes` of host memory. A real share is too small
    /// to reach the limit of the runtime. `None` restores the real charge.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_gpu::cuda::one_route::Cuda;
    /// fn charge_all_that_fits(cuda: &mut Cuda) {
    ///     let stats = cuda.stats();
    ///     cuda.charge_plans(Some(stats.pending_bytes_limit - stats.module_bytes));
    /// }
    /// ```
    pub fn charge_plans(&mut self, bytes: Option<usize>) {
        self.faults.plan_charge = bytes;
    }

    /// Breaks the runtime for good, by a panic through its own closure. The
    /// engine learns of it at its next call, as after a real failure.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_gpu::cuda::one_route::Cuda;
    /// fn fail_for_good(cuda: &mut Cuda) { cuda.break_runtime(); }
    /// ```
    pub fn break_runtime(&mut self) {
        let panics = |_: rt::RawScope<'_>| resume_unwind(Box::new("injected"));
        // SAFETY: the closure enqueues nothing.
        let call = AssertUnwindSafe(|| unsafe { self.runtime.with_raw::<()>(Vec::new(), panics) });
        drop(catch_unwind(call));
    }

    /// A view of the quarantine that works on a broken engine.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_gpu::cuda::one_route::{Cuda, QuarantineWatch};
    /// fn watch(cuda: &Cuda) -> QuarantineWatch { cuda.quarantine_watch() }
    /// ```
    pub fn quarantine_watch(&self) -> QuarantineWatch {
        QuarantineWatch(Arc::clone(&self.retirement))
    }
}

#[cfg(test)]
mod tests;
