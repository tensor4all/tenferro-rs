//! The driver context of an engine, for vendor calls that submit nothing.

use std::{fmt, ptr};

use cudarc::driver::{result, sys, DriverError};
use tenferro_core::op::Error;

/// The CUDA context of an engine, kept alive by this value.
///
/// A vendor plan is made and destroyed in the context it runs in, and its
/// destructor may run after the engine is gone. It uses this value, which
/// takes no lock of the engine or its runtime (E3a).
///
/// # Examples
///
/// ```
/// use tenferro_core::op::Error;
/// use tenferro_gpu::cuda::one_route::{Context, Cuda};
/// fn context(cuda: &Cuda) -> Result<Context, Error> { cuda.context() }
/// ```
pub struct Context {
    device: sys::CUdevice,
    raw: sys::CUcontext,
}

// SAFETY: a retained context belongs to the process and not to a thread, and
// the driver synchronises its calls.
unsafe impl Send for Context {}
// SAFETY: as above.
unsafe impl Sync for Context {}

fn failed(error: DriverError) -> Error {
    Error::Device(error.to_string())
}

impl Context {
    /// The runtime of an engine uses the primary context of its device too, so
    /// this is the same one.
    pub(super) fn retain(ordinal: usize) -> Result<Self, Error> {
        let ordinal = i32::try_from(ordinal).map_err(|error| Error::Device(error.to_string()))?;
        let device = result::device::get(ordinal).map_err(failed)?;
        // SAFETY: the driver returned this device.
        let raw = unsafe { result::primary_ctx::retain(device) }.map_err(failed)?;
        Ok(Self { device, raw })
    }

    /// Runs `call` with this context current, and then makes the previous one
    /// current again.
    ///
    /// # Errors
    /// Returns [`Error::Device`] without running `call` if the driver refuses
    /// the context.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::op::Error;
    /// use tenferro_gpu::cuda::one_route::Context;
    /// fn destroy(context: &Context, plan: impl FnOnce()) -> Result<(), Error> {
    ///     context.enter(plan)
    /// }
    /// ```
    pub fn enter<R>(&self, call: impl FnOnce() -> R) -> Result<R, Error> {
        let previous = result::ctx::get_current().map_err(failed)?;
        // SAFETY: this value retains the context.
        unsafe { result::ctx::set_current(self.raw) }.map_err(failed)?;
        let _restore = Restore(previous);
        Ok(call())
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        // SAFETY: this gives back what `retain` took, once. A failure leaves
        // the context alive, and there is nobody to tell.
        let _ = unsafe { result::primary_ctx::release(self.device) };
    }
}

impl fmt::Debug for Context {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Context")
            .field("device", &self.device)
            .finish_non_exhaustive()
    }
}

/// Makes the previous context current again, also after a panic.
struct Restore(Option<sys::CUcontext>);

impl Drop for Restore {
    fn drop(&mut self) {
        // SAFETY: it was current on this thread when the scope began.
        let _ = unsafe { result::ctx::set_current(self.0.unwrap_or(ptr::null_mut())) };
    }
}
