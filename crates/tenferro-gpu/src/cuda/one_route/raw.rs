//! Scoped raw access to the stream (E6) and the one way to submit work.

use std::{
    any::Any,
    fmt,
    panic::{catch_unwind, resume_unwind, AssertUnwindSafe},
};

use cudarc::driver::sys;
use t4a_cuda_runtime as rt;
use tenferro_core::op::Error;

use super::{
    memory::{Buffer, Memory},
    retire::Retiring,
    Cuda,
};

/// A host-side resource that the enqueued work uses, such as a vendor plan or
/// a staging buffer. The engine keeps it until the work is complete and then
/// destroys it outside the locks of the runtime.
///
/// # Examples
///
/// ```
/// use tenferro_gpu::cuda::one_route::Keepalive;
/// let _table = Keepalive::new(vec![0_u8; 1024], 1024);
/// ```
#[must_use = "pass it to `with_raw`, which keeps it until the work is complete"]
pub struct Keepalive {
    value: Box<dyn Any + Send>,
    bytes: usize,
}

impl Keepalive {
    /// Keeps `value`, which holds `bytes` of host memory. They count against
    /// the limit of the runtime for unfinished work (S5).
    ///
    /// # Examples
    ///
    /// ```
    /// use std::sync::Arc;
    /// use tenferro_gpu::cuda::one_route::Keepalive;
    /// fn share<P: Send + Sync + 'static>(plan: &Arc<P>, bytes: usize) -> Keepalive {
    ///     Keepalive::new(Arc::clone(plan), bytes)
    /// }
    /// ```
    pub fn new(value: impl Any + Send, bytes: usize) -> Self {
        Self {
            value: Box::new(value),
            bytes,
        }
    }

    #[cfg(test)]
    pub(super) fn into_value(self) -> Box<dyn Any + Send> {
        self.value
    }
}

impl fmt::Debug for Keepalive {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Keepalive")
            .field("bytes", &self.bytes)
            .finish_non_exhaustive()
    }
}

/// The stream of the engine while its context is current; see
/// [`CudaExt::with_raw`](super::CudaExt::with_raw).
///
/// # Examples
///
/// ```
/// use tenferro_core::op::Error;
/// use tenferro_gpu::cuda::one_route::{Memory, Scope};
/// fn addresses(scope: &Scope<'_>, x: &Memory, y: &Memory) -> Result<(u64, u64), Error> {
///     Ok((scope.read(x)?, scope.write(y)?))
/// }
/// ```
pub struct Scope<'a> {
    pub(super) raw: &'a rt::RawScope<'a>,
}

impl Scope<'_> {
    /// The stream that orders all work of the engine.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_gpu::cuda::one_route::Scope;
    /// fn has_stream(scope: &Scope<'_>) -> bool { !scope.stream().is_null() }
    /// ```
    pub fn stream(&self) -> sys::CUstream {
        self.raw.stream() as usize as sys::CUstream
    }

    /// The device address of memory that the work reads. The runtime keeps the
    /// allocation until the submission is published.
    ///
    /// # Errors
    /// Returns [`Error::Domain`] for memory of another engine.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::op::Error;
    /// use tenferro_gpu::cuda::one_route::{Memory, Scope};
    /// fn source(scope: &Scope<'_>, x: &Memory) -> Result<u64, Error> { scope.read(x) }
    /// ```
    pub fn read(&self, memory: &Memory) -> Result<sys::CUdeviceptr, Error> {
        let address = memory
            .with(|buffer| match buffer {
                Buffer::Fresh(buffer) => self.raw.register_uninit(buffer),
                Buffer::Filled(buffer) | Buffer::Imported(buffer, _) => self.raw.register(buffer),
            })?
            .map_err(describe)?;
        memory.read();
        Ok(address)
    }

    /// The device address of memory that the work writes, as [`read`](Self::read).
    ///
    /// # Errors
    /// Returns [`Error::Domain`] for memory of another engine, and
    /// [`Error::Device`] for memory that its provider does not allow to write.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::op::Error;
    /// use tenferro_gpu::cuda::one_route::{Memory, Scope};
    /// fn destination(scope: &Scope<'_>, y: &Memory) -> Result<u64, Error> { scope.write(y) }
    /// ```
    pub fn write(&self, memory: &Memory) -> Result<sys::CUdeviceptr, Error> {
        let address = memory
            .with(|buffer| match buffer {
                Buffer::Fresh(buffer) => self.raw.register_uninit(buffer),
                Buffer::Filled(buffer) | Buffer::Imported(buffer, _) => {
                    self.raw.register_write(buffer)
                }
            })?
            .map_err(describe)?;
        memory.wrote();
        Ok(address)
    }
}

impl fmt::Debug for Scope<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Scope").finish_non_exhaustive()
    }
}

/// An error of the runtime that leaves no work in an unknown state.
pub(super) fn describe(error: rt::Error) -> Error {
    match error {
        rt::Error::ForeignDomain => Error::Domain,
        error => Error::Device(error.to_string()),
    }
}

impl Cuda {
    /// Runs `enqueue` as one submission. All of `keep` is reserved before; if
    /// it does not fit, nothing runs (S5).
    ///
    /// After an error of `enqueue` the engine waits until the stream is idle,
    /// because part of the work may be enqueued. A panic is caught inside the
    /// scope of the runtime, which would otherwise be broken for good, and
    /// continues once the scope is closed (E5a).
    ///
    /// # Safety
    /// As for [`CudaExt::with_raw`](super::CudaExt::with_raw).
    pub(super) unsafe fn submit<R>(
        &mut self,
        keep: Vec<Keepalive>,
        enqueue: impl FnOnce(&Scope<'_>) -> Result<R, Error>,
    ) -> Result<R, Error> {
        self.prepare()?;
        // The runtime adds the sizes up unchecked before it compares them.
        let bytes = keep
            .iter()
            .try_fold(0_usize, |sum, keep| sum.checked_add(keep.bytes));
        if bytes.is_none() {
            return Err(Error::Device("the submission keeps too many bytes".into()));
        }
        let resources = keep
            .into_iter()
            .map(|keep| rt::RawResource::Keepalive {
                value: Box::new(Retiring::new(keep.value, &self.retirement)),
                bytes: keep.bytes,
            })
            .collect();
        let mut outcome = None;
        let run = |raw: rt::RawScope<'_>| {
            let scope = Scope { raw: &raw };
            outcome = Some(catch_unwind(AssertUnwindSafe(|| enqueue(&scope))));
        };
        // SAFETY: forwarded to the caller.
        let closed = unsafe { self.runtime.with_raw(resources, run) };
        match (outcome, closed) {
            (Some(Ok(Ok(value))), Ok(())) => Ok(value),
            // The work is enqueued, but its completion event is not recorded.
            (Some(Ok(Ok(_))), Err(error)) => Err(self.settle(describe(error))),
            (Some(Ok(Err(error))), _) => Err(self.settle(error)),
            (Some(Err(panic)), closed) => {
                if closed.is_err() {
                    // The panic is what gets reported; this keeps the memory
                    // if the stream cannot be proven idle either.
                    drop(self.settle(Error::Device("a kernel panicked".into())));
                }
                resume_unwind(panic)
            }
            (None, Err(error)) => Err(self.refused(error)),
            (None, Ok(())) => Err(Error::Device("the runtime skipped a submission".into())),
        }
    }

    /// The runtime refused or failed a call of its own.
    pub(super) fn refused(&mut self, error: rt::Error) -> Error {
        match error {
            rt::Error::Async { .. } | rt::Error::Broken { .. } => self.unproven(error.to_string()),
            // A driver call failed. The runtime may have enqueued work before.
            rt::Error::Driver { .. } => self.settle(describe(error)),
            error => describe(error),
        }
    }

    /// Waits until the stream is idle after `error`, which then is an ordinary
    /// one. If that fails, the engine is broken by `error` (E5).
    pub(super) fn settle(&mut self, error: Error) -> Error {
        match self.synchronize() {
            Ok(()) => error,
            Err(reason) => self.unproven(format!("{error}; completion is unproven: {reason}")),
        }
    }

    pub(super) fn unproven(&mut self, cause: String) -> Error {
        Error::EngineBroken(self.retirement.lose(cause))
    }

    /// Waits for all submitted work and destroys what it kept.
    pub(super) fn synchronize(&mut self) -> Result<(), rt::Error> {
        self.barriers += 1;
        let idle = self.prove_idle();
        if idle.is_ok() {
            self.retirement.completed();
        }
        // Whatever is on the list is finished, also if the wait failed.
        self.retirement.drain();
        idle
    }

    fn prove_idle(&mut self) -> Result<(), rt::Error> {
        #[cfg(feature = "test-hooks")]
        if let Some(failure) = self.faults.proof() {
            return Err(failure);
        }
        // The runtime looks for finished work before its barrier and not after.
        // Only the second look releases what was still running, and reports it
        // if that work failed.
        self.runtime.synchronize()?;
        self.runtime.observe()
    }

    /// Waits for all submitted work, on behalf of a kernel.
    pub(super) fn finish(&mut self) -> Result<(), Error> {
        self.prepare()?;
        self.synchronize()
            .map_err(|error| self.unproven(error.to_string()))
    }

    /// Checks that work can be submitted, and destroys what earlier work kept.
    pub(super) fn prepare(&mut self) -> Result<(), Error> {
        if let Some(cause) = self.retirement.lost() {
            return Err(Error::EngineBroken(cause));
        }
        self.retirement.drain();
        Ok(())
    }
}
