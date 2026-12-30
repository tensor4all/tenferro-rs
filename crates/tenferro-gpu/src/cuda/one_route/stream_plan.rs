//! Vendor plans that are used again before their earlier work is complete (E3,
//! E3a).

use std::{fmt, sync::Arc};

use cudarc::driver::sys;
use t4a_cuda_runtime as rt;
use tenferro_core::{op::Error, storage::Domain};

use super::{
    memory::{Buffer, Memory, ALIGNMENT},
    raw::Keepalive,
    retire::Retirement,
    Cuda, Scope,
};

/// A vendor plan with a work area, bound to the stream of one engine for good.
///
/// A cuFFT plan, for example, may be submitted again while
/// the device still works on its earlier submissions. That is sound because of
/// what this type enforces:
///
/// - Only [`Cuda::stream_plan`] makes one. It binds the stream and the work area
///   once, before the first use, and nothing binds them again.
/// - A submission borrows it mutably, so the host uses it exclusively. The
///   device runs the submissions one after another, because they are all on the
///   stream of its engine. Another engine refuses it.
/// - Every submission reserves its own share of plan and work area before its
///   first enqueue, and holds it until it is complete. Dropping this value, as
///   an eviction does, therefore destroys the plan only after the last
///   submission that used it, and outside the locks of the runtime.
/// - Once the engine could not prove the completion of some work, plans made
///   before that are refused for ever, also after a recovery.
///
/// A plan is used through [`CudaExt::with_plans`](super::CudaExt::with_plans).
/// An engine finds it again if it is the value of a
/// [`Lease`](tenferro_core::engine::Lease), which can be dropped as soon as the
/// work is submitted: it guards this handle and not the work.
///
/// # Examples
///
/// ```
/// use tenferro_core::op::Error;
/// use tenferro_gpu::cuda::one_route::{Cuda, StreamPlan};
///
/// struct Vendor;
/// fn plan(cuda: &mut Cuda) -> Result<StreamPlan<Vendor>, Error> {
///     cuda.stream_plan(Vendor, 1 << 20, |_vendor, _stream, _work_area| Ok(()))
/// }
/// ```
pub struct StreamPlan<P> {
    uses: Uses<P, Memory>,
    domain: Domain,
}

/// The handle of the host and the shares that it gives to submissions.
struct Uses<P, A> {
    shared: Arc<Shared<P, A>>,
    /// Losses of completion before the plan was made.
    losses: u64,
}

/// Destroyed with its last share, in the order of the fields: the plan before
/// its work area.
struct Shared<P, A> {
    plan: P,
    area: A,
    live: Live,
}

/// Counts one plan that is not destroyed.
struct Live(Arc<Retirement<Buffer>>);

impl Live {
    fn new(retirement: &Arc<Retirement<Buffer>>) -> Self {
        retirement.count_plan();
        Self(Arc::clone(retirement))
    }
}

impl Drop for Live {
    fn drop(&mut self) {
        self.0.uncount_plan();
    }
}

impl<P: Send + Sync + 'static, A: Send + Sync + 'static> Uses<P, A> {
    fn new(plan: P, area: A, retirement: &Arc<Retirement<Buffer>>) -> Self {
        Self {
            losses: retirement.losses(),
            shared: Arc::new(Shared {
                plan,
                area,
                live: Live::new(retirement),
            }),
        }
    }

    /// Host bytes that a share is charged with. The work area is device memory,
    /// which is no charge on them (S5).
    const CHARGE: usize = size_of::<Shared<P, A>>();

    /// What one submission keeps, for a charge of so many host bytes.
    fn share(&mut self, bytes: usize) -> Result<Keepalive, Error> {
        if self.shared.live.0.losses() != self.losses {
            return Err(Error::Device(
                "the completion of earlier work of this plan's engine was never proven".into(),
            ));
        }
        Ok(Keepalive::new(Arc::clone(&self.shared), bytes))
    }
}

impl<P> fmt::Debug for StreamPlan<P> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StreamPlan")
            .field("domain", &self.domain)
            // The host holds one share itself.
            .field("submissions", &(Arc::strong_count(&self.uses.shared) - 1))
            .finish_non_exhaustive()
    }
}

impl Cuda {
    /// Gives `plan` a work area of so many bytes and binds it to the stream of
    /// this engine. `bind` gets the stream and the address of the work area; it
    /// passes them on to the vendor and enqueues nothing.
    ///
    /// The destructor of `plan` runs without a lock of the engine or its
    /// runtime, on any thread, and perhaps after the engine is gone; see
    /// [`Context`](super::Context).
    ///
    /// Before it allocates, this destroys the plans whose last work is complete.
    /// If the device memory does not suffice, it waits once for the others.
    ///
    /// # Errors
    /// Returns the error of `bind`, [`Error::Device`] if the device memory does
    /// not suffice, and [`Error::EngineBroken`] if completion cannot be proven.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::{engine::{Execution, Lease}, op::Error};
    /// use tenferro_gpu::cuda::one_route::{Cuda, StreamPlan};
    /// struct Vendor;
    /// fn plan(e: &mut Execution<'_>, len: usize) -> Result<Lease<StreamPlan<Vendor>>, Error> {
    ///     let (cuda, mut plans) = e.device_and_plans::<Cuda>().ok_or(Error::Unsupported)?;
    ///     plans.lease(len, || cuda.stream_plan(Vendor, 16 * len, |_, _, _| Ok(())))
    /// }
    /// ```
    pub fn stream_plan<P: Send + Sync + 'static>(
        &mut self,
        plan: P,
        work_area: usize,
        bind: impl FnOnce(&P, sys::CUstream, sys::CUdeviceptr) -> Result<(), Error>,
    ) -> Result<StreamPlan<P>, Error> {
        self.prepare()?;
        if let Err(error) = self.runtime.observe() {
            return Err(self.refused(error));
        }
        self.retirement.drain();
        let area = self.work_area(work_area)?;
        // SAFETY: nothing is enqueued.
        unsafe {
            self.submit(Vec::new(), |scope| {
                bind(&plan, scope.stream(), scope.write(&area)?)
            })
        }?;
        Ok(StreamPlan {
            uses: Uses::new(plan, area, &self.retirement),
            domain: self.domain,
        })
    }

    fn work_area(&mut self, bytes: usize) -> Result<Memory, Error> {
        // Some plans need no work area, but the vendor still wants an address.
        let bytes = bytes.max(1);
        let mut buffer = self.runtime.alloc_uninit(bytes, ALIGNMENT);
        if matches!(buffer, Err(rt::Error::OutOfMemory { .. })) {
            // Evicted plans may hold their work areas until they are complete.
            self.finish()?;
            buffer = self.runtime.alloc_uninit(bytes, ALIGNMENT);
        }
        match buffer {
            Ok(buffer) => Ok(self.wrap(Buffer::Fresh(buffer))),
            Err(error) => Err(self.refused(error)),
        }
    }

    /// One submission that holds a share of each plan.
    ///
    /// # Safety
    /// As for [`CudaExt::with_plans`](super::CudaExt::with_plans).
    pub(super) unsafe fn submit_plans<P: Send + Sync + 'static, R>(
        &mut self,
        plans: &mut [&mut StreamPlan<P>],
        enqueue: impl FnOnce(&Scope<'_>, &[&P]) -> Result<R, Error>,
    ) -> Result<R, Error> {
        self.prepare()?;
        let bytes = Uses::<P, Memory>::CHARGE;
        #[cfg(feature = "test-hooks")]
        let bytes = self.faults.plan_charge.unwrap_or(bytes);
        let mut keep = Vec::with_capacity(plans.len());
        for plan in &mut *plans {
            if plan.domain != self.domain {
                return Err(Error::Domain);
            }
            keep.push(plan.uses.share(bytes)?);
        }
        let shared: Vec<&Shared<P, Memory>> = plans.iter().map(|plan| &*plan.uses.shared).collect();
        let plans: Vec<&P> = shared.iter().map(|shared| &shared.plan).collect();
        // SAFETY: forwarded to the caller.
        unsafe {
            self.submit(keep, |scope| {
                // The plans know the addresses of their work areas already.
                shared.iter().for_each(|shared| shared.area.wrote());
                enqueue(scope, &plans)
            })
        }
    }
}

#[cfg(test)]
mod tests;
