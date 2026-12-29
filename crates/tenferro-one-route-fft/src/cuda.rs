//! The CUDA kernel of [`C2c`](crate::C2c), on cuFFT.
//!
//! It serves unscaled transforms of compact operands. Scaling, conjugation
//! and operands with gaps need the combine kernel, which does not exist yet;
//! they are [`Error::Unsupported`].
//!
//! The kernel waits: it returns a plan to the engine only after the stream is
//! proven idle (E3).

mod ffi;
mod lines;
mod plan;

use std::{mem::ManuallyDrop, sync::atomic::Ordering};

use tenferro_core::{
    engine::{Execution, Lease},
    op::{Error, Operand},
    target::Target,
    tensor::DType,
};
use tenferro_gpu::cuda::{
    cudarc::driver::sys,
    one_route::{Cuda, CudaExt, Memory},
};

use crate::Direction;
use ffi::Cufft;
use lines::Lines;
use plan::{Key, Plan};

/// The most work area in bytes that a batch may use before it is split.
const WORK_AREA_LIMIT: usize = 256 << 20;

/// How many cuFFT plans this process made and gave up.
///
/// [`Engine::lease_stats`](tenferro_core::engine::Engine::lease_stats) counts
/// how often an engine used a plan again.
///
/// # Examples
///
/// ```
/// use tenferro_one_route_fft::cuda::{plan_stats, PlanStats};
/// let PlanStats { created, destroyed, quarantined, .. } = plan_stats();
/// assert!(created >= destroyed + quarantined);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct PlanStats {
    /// Plans made.
    pub created: u64,
    /// Plans destroyed.
    pub destroyed: u64,
    /// Plans kept for ever, because the device may still use them or because
    /// cuFFT did not destroy them.
    pub quarantined: u64,
}

/// The counters of all engines of this process.
///
/// # Examples
///
/// ```
/// use tenferro_one_route_fft::cuda::plan_stats;
/// let before = plan_stats();
/// assert_eq!(plan_stats().created, before.created);
/// ```
pub fn plan_stats() -> PlanStats {
    // A plan is counted here first when it is made, and last when it goes.
    let destroyed = plan::DESTROYED.load(Ordering::Relaxed);
    let quarantined = plan::QUARANTINED.load(Ordering::Relaxed);
    PlanStats {
        created: plan::CREATED.load(Ordering::Relaxed),
        destroyed,
        quarantined,
    }
}

/// The version of cuFFT, which this loads if necessary.
///
/// # Errors
/// Returns [`Error::Device`] if there is no usable cuFFT.
///
/// # Examples
///
/// ```
/// use tenferro_one_route_fft::cuda::cufft_version;
/// match cufft_version() {
///     Ok(version) => assert!(version > 0),
///     Err(error) => println!("{error}"),
/// }
/// ```
pub fn cufft_version() -> Result<i32, Error> {
    let mut version = 0;
    // SAFETY: the call writes one integer.
    let status = unsafe { (Cufft::load()?.get_version)(&mut version) };
    ffi::check("cufftGetVersion", status)?;
    Ok(version)
}

/// Transforms `x` along `axis` into the compact target `y`, without scaling.
pub(crate) fn transform(
    e: &mut Execution<'_>,
    axis: usize,
    direction: Direction,
    x: Operand<'_>,
    y: &mut Target<'_>,
) -> Result<(), Error> {
    let kind = match y.dtype() {
        DType::C32 => ffi::C2C,
        DType::C64 => ffi::Z2Z,
        _ => return Err(Error::Unsupported),
    };
    if !y.layout().is_compact() {
        return Err(Error::Layout);
    }
    let size = y.dtype().size().ok_or(Error::Unsupported)?;
    // Where the input starts, unless it is already in the target.
    let source = match &x {
        Operand::InTarget { conj: false, .. } if y.is_donated() => None,
        Operand::Read { view, conj: false } if view.layout().is_contiguous() => {
            let offset = usize::try_from(view.layout().offset()).map_err(|_| Error::Layout)?;
            let memory = view.device::<Memory>().ok_or(Error::Placement)?;
            Some((memory, offset * size))
        }
        _ => return Err(Error::Unsupported),
    };
    let dims = y.layout().dims();
    let elements: usize = dims.iter().product();
    if elements == 0 {
        let token = e.submission_token(y)?;
        // SAFETY: there is no element.
        return unsafe { y.finish_enqueued(token) };
    }
    let lines = Lines::new(dims, axis);
    if lines.len == 1 {
        // The transform is the identity.
        return copy(e, source, y, elements * size);
    }

    let runs = {
        let (cuda, mut plans) = e.device_and_plans::<Cuda>().ok_or(Error::Unsupported)?;
        let limit = (!lines.is_single()).then_some(WORK_AREA_LIMIT);
        lines.split(|batch| {
            let key = Key {
                kind,
                direction: match direction {
                    Direction::Forward => ffi::FORWARD,
                    Direction::Inverse => ffi::INVERSE,
                },
                len: lines.len,
                batch,
                stride: lines.stride,
                dist: lines.dist,
                in_place: source.is_none(),
                work_area_limit: limit,
            };
            let plan: Lease<Plan> = plans.lease(key, || Plan::new(cuda, &key))?;
            let taken = plan.lines();
            Ok::<_, Error>((plan, taken))
        })
    };
    let runs = match runs {
        Ok(runs) => runs,
        // The device was lost while a plan was made.
        Err(Error::EngineBroken(cause)) => return Err(e.completion_unproven(cause)),
        Err(error) => return Err(error),
    };
    // From here on the plans are kept for ever unless the stream is proven
    // idle, also if a panic passes.
    let runs = ManuallyDrop::new(runs);

    let token = e.submission_token(y)?;
    let target = y.device::<Memory>().ok_or(Error::Placement)?;
    // SAFETY: the lines of all launches are the elements of a compact tensor
    // with the extents of `y`, which both operands hold. The plans and their
    // work areas are the only other resources, and the wait below keeps them.
    let enqueued = unsafe {
        e.with_raw(Vec::new(), |scope| {
            let to = scope.write(target)?;
            let from = match source {
                Some((memory, offset)) => scope.read(memory)? + offset as u64,
                None => to,
            };
            for run in runs.iter() {
                run.plan.bind(scope)?;
            }
            for (plan, start) in lines.launches(&runs) {
                let start = (start * size) as u64;
                plan.launch(from + start, to + start)?;
            }
            Ok(())
        })
    };
    // After an error the engine has waited already.
    let finished = enqueued.and_then(|()| e.wait());
    if matches!(finished, Err(Error::EngineBroken(_))) {
        plan::QUARANTINED.fetch_add(runs.len() as u64, Ordering::Relaxed);
    } else {
        drop(ManuallyDrop::into_inner(runs));
    }
    finished?;
    // SAFETY: the launches wrote every element.
    unsafe { y.finish_enqueued(token) }
}

/// Copies the elements of `source`, if they are not in the target already.
fn copy(
    e: &mut Execution<'_>,
    source: Option<(&Memory, usize)>,
    y: &mut Target<'_>,
    bytes: usize,
) -> Result<(), Error> {
    let token = e.submission_token(y)?;
    if let Some((memory, offset)) = source {
        let target = y.device::<Memory>().ok_or(Error::Placement)?;
        // SAFETY: both hold the elements of `y`, which are `bytes` long. The
        // stream orders the copy before the release of either memory.
        unsafe {
            e.with_raw(Vec::new(), |scope| {
                let (from, to) = (scope.read(memory)? + offset as u64, scope.write(target)?);
                sys::cuMemcpyDtoDAsync_v2(to, from, bytes, scope.stream())
                    .result()
                    .map_err(|error| Error::Device(error.to_string()))
            })
        }?;
    }
    // SAFETY: the copy, or the caller of the donated operand, wrote them all.
    unsafe { y.finish_enqueued(token) }
}
