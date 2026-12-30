//! The CUDA kernel of [`C2c`](crate::C2c), on cuFFT.
//!
//! It writes a compact target. The engine copies or combines the result into
//! any other one (K4).
//!
//! It does not wait (E3). A plan goes back to the engine as soon as its work is
//! enqueued, and a later call may enqueue it again behind that work, on the same
//! stream. Every call keeps its own share of plan and work area until its work
//! is complete, so that evicting the plan is safe at any time (E3a).

mod ffi;
mod lines;
mod plan;

use std::sync::atomic::Ordering;

use tenferro_core::{
    engine::{Execution, Lease},
    layout::Layout,
    op::{Error, Operand},
    target::{Coeff, Target, TargetMode},
    tensor::DType,
};
use tenferro_gpu::cuda::one_route::{Cuda, CudaExt, Memory, Scope};

use crate::{C2c, Direction};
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
    /// Plans that cuFFT did not destroy. A plan that unproven work may still use
    /// is in no count but the first until that work is seen complete;
    /// [`DeviceStats::stream_plans`](tenferro_gpu::cuda::one_route::DeviceStats::stream_plans)
    /// has the plans that are left.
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

/// Panics in place of the `nth` launch of cuFFT on this thread, counted from one
/// (feature `test-hooks`).
///
/// # Examples
///
/// ```
/// tenferro_one_route_fft::cuda::panic_at_launch(2);
/// ```
#[cfg(feature = "test-hooks")]
pub fn panic_at_launch(nth: u32) {
    ffi::faults::arm_panic(nth);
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

/// Runs `op` from `x` into the compact target `y`.
///
/// cuFFT reads a contiguous operand where it is. An operand with gaps or a
/// conjugate is copied into the target first and transformed there.
pub(crate) fn transform(
    e: &mut Execution<'_>,
    op: &C2c,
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
    let axis = op.axis(layout.dims().len())?;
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

    let work = Work {
        source,
        lines,
        key: Key {
            kind,
            direction: match op.direction {
                Direction::Forward => ffi::FORWARD,
                Direction::Inverse => ffi::INVERSE,
            },
            len: lines.len,
            batch: lines.batch,
            stride: lines.stride,
            dist: lines.dist,
            in_place: !matches!(source, Source::Direct(..)),
            work_area_limit: (!lines.is_single()).then_some(WORK_AREA_LIMIT),
        },
        scale: op.scale(lines.len),
        layout: &layout,
        dtype,
        size,
    };
    // SAFETY: `y` is a compact target, and `work` was made for it.
    unsafe {
        if lines.len == 1 {
            let token = e.submission_token(y)?;
            work.prepare(e, y.device::<Memory>().ok_or(Error::Placement)?)?;
            // The copy or the caller of the donated operand wrote every element.
            return y.finish_enqueued(token);
        }
        run(e, &work, y)
    }
}

/// Enqueues `work`, and does not wait for it.
///
/// The submission keeps shares of the plans, and the runtime gives them up only
/// for a proven completion. So the plans may go back to the engine at any time,
/// also with an error or a panic. If completion is lost, nobody uses them again,
/// and the proof of a recovery destroys them (E3a, E5a).
///
/// # Safety
/// `work` was made for the compact target `y`, and has lines to transform.
unsafe fn run(e: &mut Execution<'_>, work: &Work<'_>, y: &mut Target<'_>) -> Result<(), Error> {
    let mut runs = work.plans(e)?;
    let token = e.submission_token(y)?;
    let target = y.device::<Memory>().ok_or(Error::Placement)?;
    let mut plans: Vec<_> = runs.plans.iter_mut().map(|plan| plan.bound()).collect();
    // SAFETY: forwarded to the caller. The plans were bound when they were made,
    // and the launches use only them and the operands. The scaling comes after
    // the launches, which wrote every element.
    unsafe {
        work.prepare(e, target)?;
        // After an ordinary error the engine has waited until the stream was
        // idle, or it has enqueued nothing.
        e.with_plans(&mut plans, |scope, plans| {
            work.launch(scope, target, &runs.runs, |plan, from, to| {
                plans[plan].launch(from, to)
            })
        })?;
        work.finish(e, target)?;
        y.finish_enqueued(token)
    }
}

/// What one call does.
struct Work<'a> {
    source: Source<'a>,
    lines: Lines,
    /// The key of a plan that takes all lines of a block.
    key: Key,
    scale: Option<f64>,
    /// The compact layout of the target.
    layout: &'a Layout,
    dtype: DType,
    /// Bytes of one element.
    size: usize,
}

/// Plans, and the runs of launches that name them by their index.
struct Runs {
    plans: Vec<Lease<Plan>>,
    runs: Vec<Run<usize>>,
}

impl Work<'_> {
    /// Takes the plans from the engine, or makes them.
    fn plans(&self, e: &mut Execution<'_>) -> Result<Runs, Error> {
        let (cuda, mut cache) = e.device_and_plans::<Cuda>().ok_or(Error::Unsupported)?;
        let mut plans = Vec::new();
        let runs = self.lines.split(|batch| {
            let key = Key { batch, ..self.key };
            let plan: Lease<Plan> = cache.lease(key, || Plan::new(cuda, &key))?;
            let taken = plan.lines();
            plans.push(plan);
            Ok((plans.len() - 1, taken))
        });
        match runs {
            Ok(runs) => Ok(Runs { plans, runs }),
            // The device was lost while a plan was made.
            Err(Error::EngineBroken(cause)) => Err(e.completion_unproven(cause)),
            Err(error) => Err(error),
        }
    }

    /// Enqueues the copy into the target `y`, if the source needs one.
    ///
    /// # Safety
    /// `y` is the memory of the target that this was made for.
    unsafe fn prepare(&self, e: &mut Execution<'_>, y: &Memory) -> Result<(), Error> {
        let y = (y, self.layout);
        let (x, conj) = match self.source {
            Source::Target { conj: true } => (y, true),
            Source::Copied(memory, layout, conj) => ((memory, layout), conj),
            Source::Target { conj: false } | Source::Direct(..) => return Ok(()),
        };
        // SAFETY: the operand is initialised. It is the target itself, element
        // by element, or the core keeps it apart from the target.
        unsafe { e.update(self.dtype, x, conj, y, TargetMode::Overwrite) }
    }

    /// Calls `launch` with the plan and the two addresses of every launch.
    fn launch(
        &self,
        scope: &Scope<'_>,
        y: &Memory,
        runs: &[Run<usize>],
        launch: impl Fn(usize, u64, u64) -> Result<(), Error>,
    ) -> Result<(), Error> {
        let to = scope.write(y)?;
        let from = match self.source {
            Source::Direct(memory, offset) => scope.read(memory)? + offset,
            _ => to,
        };
        for (&plan, start) in self.lines.launches(runs) {
            let start = (start * self.size) as u64;
            launch(plan, from + start, to + start)?;
        }
        Ok(())
    }

    /// Enqueues the scaling.
    ///
    /// # Safety
    /// As for [`prepare`](Self::prepare), and every element of `y` is written.
    unsafe fn finish(&self, e: &mut Execution<'_>, y: &Memory) -> Result<(), Error> {
        let Some(scale) = self.scale else {
            return Ok(());
        };
        // Each complex number is two real ones, which are scaled in place.
        let elements: usize = self.layout.dims().iter().product();
        let numbers = Layout::compact(&[2 * elements]).map_err(|_| Error::Layout)?;
        let real = if self.dtype == DType::C32 {
            DType::F32
        } else {
            DType::F64
        };
        let mode = TargetMode::Combine {
            alpha: Coeff::real(scale),
            beta: Coeff::real(0.0),
        };
        let y = (y, &numbers);
        // SAFETY: forwarded to the caller.
        unsafe { e.update(real, y, false, y, mode) }
    }
}

/// Where the elements to transform are.
#[derive(Clone, Copy)]
enum Source<'a> {
    /// In the target already.
    Target { conj: bool },
    /// So many bytes after the start of an operand, without gaps.
    Direct(&'a Memory, u64),
    /// In an operand that has to be copied into the target.
    Copied(&'a Memory, &'a Layout, bool),
}
