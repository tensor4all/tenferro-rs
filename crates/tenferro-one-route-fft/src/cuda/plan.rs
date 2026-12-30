//! One cuFFT plan with its work area.
//!
//! The order of the vendor calls and the way a batch shrinks to the limit of
//! its work area are those of `tenferro-fft` (tensor4all/tenferro-sci-rs
//! `87032c7`, `crates/tenferro-fft/src/cuda/{descriptor,plan}.rs`,
//! MIT OR Apache-2.0). Ownership is new.

use std::{
    ffi::c_void,
    mem::ManuallyDrop,
    sync::atomic::{AtomicU64, Ordering},
};

use tenferro_core::op::Error;
use tenferro_gpu::cuda::{
    cudarc::driver::sys::{CUdeviceptr, CUstream},
    one_route::{self, Context, Cuda, Memory, Scope},
};

use super::ffi::{self, check, Cufft, Handle};

pub(super) static CREATED: AtomicU64 = AtomicU64::new(0);
pub(super) static DESTROYED: AtomicU64 = AtomicU64::new(0);
pub(super) static QUARANTINED: AtomicU64 = AtomicU64::new(0);

/// Everything that a plan depends on. The number of blocks is not part of it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct Key {
    /// [`ffi::C2C`] or [`ffi::Z2Z`].
    pub(super) kind: i32,
    /// [`ffi::FORWARD`] or [`ffi::INVERSE`].
    pub(super) direction: i32,
    pub(super) len: usize,
    /// The lines that are left. The plan may take fewer.
    pub(super) batch: usize,
    pub(super) stride: usize,
    pub(super) dist: usize,
    pub(super) in_place: bool,
    /// The most bytes of work area; `None` if the batch cannot be split.
    pub(super) work_area_limit: Option<usize>,
}

/// The plan of the form that waits: a cuFFT plan, its work area and the context
/// of both.
///
/// Whoever drops it has proven that the device does not use it any more.
pub(super) struct Plan {
    // Destroyed before its work area is released.
    vendor: Retained,
    area: Memory,
}

impl Plan {
    /// Makes a plan for at most `key.batch` lines.
    pub(super) fn new(cuda: &mut Cuda, key: &Key) -> Result<Self, Error> {
        let vendor = Retained::new(cuda, key)?;
        // Some plans need no work area, but cuFFT still wants a valid address.
        let area = cuda.memory(vendor.vendor.work_area.max(1))?;
        Ok(Self { vendor, area })
    }

    /// The lines that one launch transforms.
    pub(super) fn lines(&self) -> usize {
        self.vendor.vendor.lines
    }

    /// Prepares launches on the stream of `scope`. It enqueues nothing.
    pub(super) fn bind(&self, scope: &Scope<'_>) -> Result<(), Error> {
        let area = scope.write(&self.area)?;
        self.vendor.vendor.bind(scope.stream(), area)
    }

    /// Enqueues one launch.
    ///
    /// # Safety
    /// The plan is bound in the scope that is open. Its lines, counted from
    /// `from` and `to`, lie in memory that the scope may read and write. The
    /// addresses are equal exactly if the key says `in_place`.
    pub(super) unsafe fn launch(&self, from: CUdeviceptr, to: CUdeviceptr) -> Result<(), Error> {
        // SAFETY: forwarded to the caller.
        unsafe { self.vendor.launch(from, to) }
    }
}

/// The plan of the form that does not wait. The engine bound it for good, and
/// destroys it after its last submission.
pub(super) struct StreamPlan {
    bound: one_route::StreamPlan<Retained>,
    lines: usize,
}

impl StreamPlan {
    /// Makes a plan for at most `key.batch` lines.
    pub(super) fn new(cuda: &mut Cuda, key: &Key) -> Result<Self, Error> {
        let vendor = Retained::new(cuda, key)?;
        let (lines, bytes) = (vendor.vendor.lines, vendor.vendor.work_area);
        let bind = |plan: &Retained, stream, area| plan.vendor.bind(stream, area);
        let bound = cuda.stream_plan(vendor, bytes, bind)?;
        Ok(Self { bound, lines })
    }

    /// The lines that one launch transforms.
    pub(super) fn lines(&self) -> usize {
        self.lines
    }

    pub(super) fn bound(&mut self) -> &mut one_route::StreamPlan<Retained> {
        &mut self.bound
    }
}

/// A plan that enters its context to be destroyed.
pub(super) struct Retained {
    vendor: ManuallyDrop<Vendor>,
    context: Context,
}

impl Retained {
    fn new(cuda: &mut Cuda, key: &Key) -> Result<Self, Error> {
        let cufft = Cufft::load()?;
        let context = cuda.context()?;
        let vendor = context.enter(|| Vendor::new(cufft, key))??;
        CREATED.fetch_add(1, Ordering::Relaxed);
        Ok(Self {
            vendor: ManuallyDrop::new(vendor),
            context,
        })
    }

    /// Enqueues one launch.
    ///
    /// # Safety
    /// As for [`Plan::launch`].
    pub(super) unsafe fn launch(&self, from: CUdeviceptr, to: CUdeviceptr) -> Result<(), Error> {
        // SAFETY: forwarded to the caller.
        unsafe { self.vendor.launch(from, to) }
    }
}

impl Drop for Retained {
    fn drop(&mut self) {
        let destroyed = self.context.enter(|| self.vendor.destroy());
        let counter = match destroyed {
            Ok(Ok(())) => &DESTROYED,
            // cuFFT keeps the plan. Its work is complete, so nothing else is
            // affected, and there is no caller to tell.
            _ => &QUARANTINED,
        };
        counter.fetch_add(1, Ordering::Relaxed);
    }
}

/// A plan of cuFFT. It is made, used and dropped while its context is current.
struct Vendor {
    cufft: &'static Cufft,
    handle: Handle,
    kind: i32,
    direction: i32,
    lines: usize,
    /// Bytes of the work area.
    work_area: usize,
}

impl Vendor {
    /// The query of the size is documented as an estimate, so the size of the
    /// finished plan decides. A plan that is too large is destroyed, and then
    /// one for fewer lines is made.
    fn new(cufft: &'static Cufft, key: &Key) -> Result<Self, Error> {
        let mut layout = Layout::new(key)?;
        loop {
            let mut plan = Self {
                cufft,
                handle: create(cufft)?,
                kind: key.kind,
                direction: key.direction,
                lines: 0,
                work_area: 0,
            };
            // SAFETY: the plan was just created.
            check("cufftSetAutoAllocation", unsafe {
                (cufft.set_auto_allocation)(plan.handle, 0)
            })?;
            if let Some(limit) = key.work_area_limit {
                loop {
                    let name = "cufftGetSizeMany64";
                    let bytes = layout.call(name, cufft.get_size_many, plan.handle)?;
                    if bytes <= limit {
                        break;
                    }
                    layout.shrink(bytes, limit)?;
                }
            }
            let bytes = layout.call("cufftMakePlanMany64", cufft.make_plan_many, plan.handle)?;
            match key.work_area_limit {
                Some(limit) if bytes > limit => layout.shrink(bytes, limit)?,
                _ => {
                    // It is between 1 and `key.batch`.
                    plan.lines = layout.batch as usize;
                    plan.work_area = bytes;
                    return Ok(plan);
                }
            }
        }
    }

    fn bind(&self, stream: CUstream, area: CUdeviceptr) -> Result<(), Error> {
        // SAFETY: the plan is alive, and both calls only store an address.
        unsafe {
            let status = (self.cufft.set_stream)(self.handle, stream.cast());
            check("cufftSetStream", status)?;
            let status = (self.cufft.set_work_area)(self.handle, address(area));
            check("cufftSetWorkArea", status)
        }
    }

    /// # Safety
    /// As for [`Plan::launch`].
    unsafe fn launch(&self, from: CUdeviceptr, to: CUdeviceptr) -> Result<(), Error> {
        let (name, exec) = if self.kind == ffi::C2C {
            ("cufftExecC2C", self.cufft.exec_c2c)
        } else {
            ("cufftExecZ2Z", self.cufft.exec_z2z)
        };
        // SAFETY: forwarded to the caller.
        let status = unsafe { exec(self.handle, address(from), address(to), self.direction) };
        check(name, status)
    }

    /// Call it once.
    fn destroy(&self) -> Result<(), Error> {
        // SAFETY: the plan is alive, and nobody uses it afterwards.
        check("cufftDestroy", unsafe { (self.cufft.destroy)(self.handle) })
    }
}

impl Drop for Vendor {
    /// Only for plans that were never used; the others are in [`Retained`].
    fn drop(&mut self) {
        drop(self.destroy());
    }
}

fn create(cufft: &Cufft) -> Result<Handle, Error> {
    let mut handle = 0;
    // SAFETY: the call writes one handle.
    check("cufftCreate", unsafe { (cufft.create)(&mut handle) })?;
    Ok(handle)
}

fn address(device: CUdeviceptr) -> *mut c_void {
    device as usize as *mut c_void
}

/// The arguments that `cufftMakePlanMany64` and its size query share.
struct Layout {
    len: i64,
    stride: i64,
    dist: i64,
    kind: i32,
    batch: i64,
}

impl Layout {
    fn new(key: &Key) -> Result<Self, Error> {
        let int = |value: usize| i64::try_from(value).map_err(|_| Error::Shape);
        Ok(Self {
            len: int(key.len)?,
            stride: int(key.stride)?,
            dist: int(key.dist)?,
            kind: key.kind,
            batch: int(key.batch)?,
        })
    }

    /// Returns the bytes of the work area.
    fn call(&self, name: &str, call: ffi::PlanMany, handle: Handle) -> Result<usize, Error> {
        // Without the embedding, cuFFT would ignore stride and distance.
        let (mut len, mut from, mut to) = (self.len, self.len, self.len);
        let (stride, dist) = (self.stride, self.dist);
        let mut bytes = 0;
        // SAFETY: every pointer names one local integer, which is enough for
        // rank 1, and the handle has no plan yet.
        let status = unsafe {
            call(
                handle, 1, &mut len, &mut from, stride, dist, &mut to, stride, dist, self.kind,
                self.batch, &mut bytes,
            )
        };
        check(name, status)?;
        Ok(bytes)
    }

    /// Lowers the batch, which needs `bytes` and so more than `limit`.
    fn shrink(&mut self, bytes: usize, limit: usize) -> Result<(), Error> {
        if self.batch == 1 {
            return Err(Error::Device(format!(
                "one line of an FFT of length {} needs a work area of {bytes} bytes, \
                 more than the limit of {limit}",
                self.len
            )));
        }
        // The quotient is smaller than the batch.
        let fitting = self.batch as u128 * limit as u128 / bytes as u128;
        self.batch = (fitting as i64).max(1);
        Ok(())
    }
}

#[cfg(test)]
mod tests;
