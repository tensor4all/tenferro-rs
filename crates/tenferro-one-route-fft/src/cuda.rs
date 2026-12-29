//! The CUDA kernel of [`C2c`](crate::C2c), on cuFFT.
//!
//! It writes a compact target. The engine copies or combines the result into
//! any other one (K4).
//!
//! The kernel waits once, at the end: it returns a plan to the engine only
//! after the stream is proven idle (E3).

mod ffi;
mod lines;
mod plan;

use std::{mem::ManuallyDrop, sync::atomic::Ordering};

use tenferro_core::{
    engine::{Execution, Lease},
    layout::Layout,
    op::{Error, Operand},
    target::{Coeff, Target, TargetMode},
    tensor::DType,
};
use tenferro_gpu::cuda::one_route::{Cuda, CudaExt, Memory};

use crate::Direction;
use ffi::Cufft;
use lines::{Lines, Run};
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

/// Lets the `nth` launch of cuFFT on this thread fail, counted from one, as if
/// cuFFT had refused it (feature `test-hooks`).
///
/// # Examples
///
/// ```
/// tenferro_one_route_fft::cuda::fail_launch(2);
/// ```
#[cfg(feature = "test-hooks")]
pub fn fail_launch(nth: u32) {
    ffi::faults::arm(nth);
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

/// Transforms `x` along `axis` into the compact target `y`, and multiplies the
/// result by `scale`.
///
/// cuFFT reads a contiguous operand where it is. An operand with gaps or a
/// conjugate is copied into the target first and transformed there.
pub(crate) fn transform(
    e: &mut Execution<'_>,
    axis: usize,
    direction: Direction,
    scale: Option<f64>,
    x: Operand<'_>,
    y: &mut Target<'_>,
) -> Result<(), Error> {
    let dtype = y.dtype();
    let kind = match dtype {
        DType::C32 => ffi::C2C,
        DType::C64 => ffi::Z2Z,
        _ => return Err(Error::Unsupported),
    };
    if !y.layout().is_compact() {
        return Err(Error::Layout);
    }
    let size = dtype.size().ok_or(Error::Unsupported)?;
    let layout = y.layout().clone();
    let elements: usize = layout.dims().iter().product();
    if elements == 0 {
        let token = e.submission_token(y)?;
        // SAFETY: there is no element.
        return unsafe { y.finish_enqueued(token) };
    }
    let lines = Lines::new(layout.dims(), axis);
    let source = match &x {
        Operand::InTarget { conj, .. } if y.is_donated() => Source::Target { conj: *conj },
        Operand::InTarget { .. } => return Err(Error::Unsupported),
        Operand::Read { view, conj } => {
            let memory = view.device::<Memory>().ok_or(Error::Placement)?;
            let from = view.layout();
            if !from.is_contiguous() {
                e.count_packed(elements);
            }
            // A line of one element is its own transform, so it is only copied.
            if from.is_contiguous() && !conj && lines.len > 1 {
                let offset = usize::try_from(from.offset()).map_err(|_| Error::Layout)?;
                Source::Direct(memory, (offset * size) as u64)
            } else {
                Source::Copied(memory, from, *conj)
            }
        }
    };

    let runs = if lines.len > 1 {
        let in_place = !matches!(source, Source::Direct(..));
        match plans(e, kind, direction, in_place, &lines) {
            // The device was lost while a plan was made.
            Err(Error::EngineBroken(cause)) => return Err(e.completion_unproven(cause)),
            runs => runs?,
        }
    } else {
        Vec::new()
    };
    // From here on the plans are kept for ever unless the stream is proven
    // idle, also if a panic passes.
    let runs = ManuallyDrop::new(runs);

    let token = e.submission_token(y)?;
    let target = y.device::<Memory>().ok_or(Error::Placement)?;
    let out = (target, &layout);
    // SAFETY: `y` is a compact target, and `source`, `lines` and `runs` were
    // made for it. The code below keeps the plans until the stream is idle.
    let mut launched = false;
    let enqueued = unsafe {
        enqueue(
            e,
            &source,
            &lines,
            &runs,
            scale,
            (out, dtype),
            &mut launched,
        )
    };
    if !runs.is_empty() {
        // Launches may be queued after an error too.
        let idle = if launched { e.wait() } else { Ok(()) };
        if idle.is_err() {
            plan::QUARANTINED.fetch_add(runs.len() as u64, Ordering::Relaxed);
        } else {
            drop(ManuallyDrop::into_inner(runs));
        }
        enqueued.and(idle)?;
    } else {
        enqueued?;
    }
    // SAFETY: the launches, the copy or the caller of the donated operand wrote
    // every element.
    unsafe { y.finish_enqueued(token) }
}

/// Where the elements to transform are.
enum Source<'a> {
    /// In the target already.
    Target { conj: bool },
    /// So many bytes after the start of an operand, without gaps.
    Direct(&'a Memory, u64),
    /// In an operand that has to be copied into the target.
    Copied(&'a Memory, &'a Layout, bool),
}

type Runs = Vec<Run<Lease<Plan>>>;

/// Takes the plans for `lines` from the engine, or makes them.
fn plans(
    e: &mut Execution<'_>,
    kind: i32,
    direction: Direction,
    in_place: bool,
    lines: &Lines,
) -> Result<Runs, Error> {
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
            in_place,
            work_area_limit: limit,
        };
        let plan: Lease<Plan> = plans.lease(key, || Plan::new(cuda, &key))?;
        let taken = plan.lines();
        Ok((plan, taken))
    })
}

/// Enqueues the copy that `source` needs, all launches of `runs`, and the
/// scaling. `launched` tells whether a launch may still be running.
///
/// # Safety
/// The memory of `y` is the target of the running call. Its compact layout
/// holds the elements of `lines`, which are of the complex `dtype`, and the
/// operand has the same extents. The caller keeps `runs` until the work is
/// complete.
unsafe fn enqueue(
    e: &mut Execution<'_>,
    source: &Source<'_>,
    lines: &Lines,
    runs: &Runs,
    scale: Option<f64>,
    (y, dtype): ((&Memory, &Layout), DType),
    launched: &mut bool,
) -> Result<(), Error> {
    let copied = match *source {
        Source::Target { conj: true } => Some((y, true)),
        Source::Copied(memory, layout, conj) => Some(((memory, layout), conj)),
        Source::Target { conj: false } | Source::Direct(..) => None,
    };
    if let Some((x, conj)) = copied {
        // SAFETY: the operand is initialised. It is the target itself, element
        // by element, or the core keeps it apart from the target.
        unsafe { e.update(dtype, x, conj, y, TargetMode::Overwrite) }?;
    }
    if runs.is_empty() {
        // Lines of one element, for which `scale` is one.
        return Ok(());
    }
    let size = dtype.size().ok_or(Error::Unsupported)?;
    // SAFETY: the lines of all launches are the elements of a compact tensor,
    // which both operands hold. The plans and their work areas are the only
    // other resources, and the caller keeps them.
    let submitted = unsafe {
        e.with_raw(Vec::new(), |scope| {
            let to = scope.write(y.0)?;
            let from = match *source {
                Source::Direct(memory, offset) => scope.read(memory)? + offset,
                _ => to,
            };
            for run in runs {
                run.plan.bind(scope)?;
            }
            for (plan, start) in lines.launches(runs) {
                let start = (start * size) as u64;
                plan.launch(from + start, to + start)?;
            }
            Ok(())
        })
    };
    // After an ordinary error the engine has waited until the stream was idle,
    // or it has enqueued nothing.
    *launched = matches!(submitted, Ok(()) | Err(Error::EngineBroken(_)));
    submitted?;
    let Some(scale) = scale else {
        return Ok(());
    };
    // Each complex number is two real ones, which are scaled in place.
    let elements: usize = y.1.dims().iter().product();
    let numbers = Layout::compact(&[2 * elements]).map_err(|_| Error::Layout)?;
    let real = if dtype == DType::C32 {
        DType::F32
    } else {
        DType::F64
    };
    let mode = TargetMode::Combine {
        alpha: Coeff::real(scale),
        beta: Coeff::real(0.0),
    };
    let y = (y.0, &numbers);
    // SAFETY: the launches wrote every element of the target.
    unsafe { e.update(real, y, false, y, mode) }
}
