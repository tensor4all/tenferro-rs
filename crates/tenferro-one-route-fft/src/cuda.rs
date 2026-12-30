//! The CUDA kernel of [`C2c`](crate::C2c), on cuFFT.
//!
//! It writes a compact target. The engine copies or combines the result into
//! any other one (K4).
//!
//! There are two forms of it, and a measurement decides which one stays. That of
//! [`C2c`](crate::C2c) waits once, at the end: it returns a plan to the engine
//! only after the stream is proven idle (E3). That of [`Retiring`] never waits:
//! the plan is used again behind its earlier work, on the same stream.

mod ffi;
mod lines;
mod plan;

use std::{mem::ManuallyDrop, sync::atomic::Ordering};

use tenferro_core::{
    engine::{EngineTarget, Execution, Lease},
    layout::Layout,
    op::{Alias, Call, Error, Meta, Metas, Op, Operand, Shapes, Support},
    target::{Coeff, Target, TargetMeta, TargetMode},
    tensor::DType,
};
use tenferro_cpu::one_route::CpuExt;
use tenferro_gpu::cuda::one_route::{Cuda, CudaExt, Memory, Scope};

use crate::{C2c, Direction};
use ffi::Cufft;
use lines::{Lines, Run};
use plan::{Key, Plan, StreamPlan};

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
    /// cuFFT did not destroy them. A plan of [`Retiring`] that unfinished work
    /// keeps is not counted here, because a recovery may still destroy it.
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

/// The transform of [`C2c`] in the form that does not wait on a CUDA engine.
///
/// It gives its plan back as soon as the work is enqueued, and a later call may
/// enqueue the same plan behind it. Every call keeps its own share of plan and
/// work area until its work is complete, so that evicting the plan is safe at
/// any time. On the host it is the same as [`C2c`].
///
/// It exists to be compared with [`C2c`], which waits; only one form will stay.
///
/// # Examples
///
/// ```
/// use num_complex::Complex64;
/// use tenferro_core::{op::apply, tensor::Tensor};
/// use tenferro_one_route_fft::{cuda::Retiring, C2c, Direction, Normalisation};
///
/// let op = Retiring(C2c {
///     axis: 0,
///     direction: Direction::Forward,
///     normalisation: Normalisation::Backward,
/// });
/// let x = Tensor::new([2], &[Complex64::new(3.0, 0.0), Complex64::new(1.0, 0.0)])?;
/// let y = apply(&op, &mut tenferro_cpu::one_route::serial(), [&x])?;
/// assert_eq!(y.map()?.host::<Complex64>()?.data()[1], Complex64::new(2.0, 0.0));
/// # Ok::<(), tenferro_core::op::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Retiring(pub C2c);

impl Op for Retiring {
    fn infer(&self, cx: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        self.0.infer(cx, x, y)
    }

    fn aliases(&self) -> &[Alias] {
        self.0.aliases()
    }

    fn support(&self, target: &EngineTarget, x: &[Meta], y: &[TargetMeta<'_>]) -> Support {
        self.0.support(target, x, y)
    }

    fn run(&self, call: Call<'_>) -> Result<(), Error> {
        let (mut e, x, y) = call.open(self)?;
        let ([x], [y]) = (x, y) else {
            return Err(Error::Shape);
        };
        if e.cpu().is_none() {
            transform(&mut e, &self.0, Form::Retire, *x, y)
        } else {
            self.0.on_host(&mut e, *x, y)
        }
    }
}

/// How a call gives its plans back.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Form {
    /// After the stream is idle.
    Wait,
    /// At once.
    Retire,
}

/// Runs `op` from `x` into the compact target `y`.
///
/// cuFFT reads a contiguous operand where it is. An operand with gaps or a
/// conjugate is copied into the target first and transformed there.
pub(crate) fn transform(
    e: &mut Execution<'_>,
    op: &C2c,
    form: Form,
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
        match form {
            Form::Wait => wait(e, &work, y),
            Form::Retire => retire(e, &work, y),
        }
    }
}

/// The form of [`C2c`]: it keeps its plans until the stream is idle.
///
/// # Safety
/// `work` was made for the compact target `y`, and has lines to transform.
unsafe fn wait(e: &mut Execution<'_>, work: &Work<'_>, y: &mut Target<'_>) -> Result<(), Error> {
    let runs = work.plans(e, Plan::new, Plan::lines)?;
    let token = e.submission_token(y)?;
    let target = y.device::<Memory>().ok_or(Error::Placement)?;
    // From here on the plans are kept for ever unless the stream is proven
    // idle, also if a panic passes.
    let runs = ManuallyDrop::new(runs);
    let mut launched = false;
    // SAFETY: forwarded to the caller. The code below keeps the plans until the
    // stream is idle.
    let enqueued = unsafe { enqueue(e, work, &runs, target, &mut launched) };
    // Launches may be queued after an error too.
    let idle = if launched { e.wait() } else { Ok(()) };
    if idle.is_err() {
        plan::QUARANTINED.fetch_add(runs.plans.len() as u64, Ordering::Relaxed);
    } else {
        drop(ManuallyDrop::into_inner(runs));
    }
    enqueued.and(idle)?;
    // SAFETY: the launches wrote every element.
    unsafe { y.finish_enqueued(token) }
}

/// The form of [`Retiring`]: the submission keeps shares of the plans, so that
/// the plans themselves go back to the engine when this returns.
///
/// # Safety
/// As for [`wait`].
unsafe fn retire(e: &mut Execution<'_>, work: &Work<'_>, y: &mut Target<'_>) -> Result<(), Error> {
    let mut runs = work.plans(e, StreamPlan::new, StreamPlan::lines)?;
    let token = e.submission_token(y)?;
    let target = y.device::<Memory>().ok_or(Error::Placement)?;
    let mut plans: Vec<_> = runs.plans.iter_mut().map(|plan| plan.bound()).collect();
    // SAFETY: forwarded to the caller. The plans were bound when they were made,
    // and the launches use only them and the operands. The scaling comes after
    // the launches, which wrote every element.
    unsafe {
        work.prepare(e, target)?;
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
struct Runs<P> {
    plans: Vec<Lease<P>>,
    runs: Vec<Run<usize>>,
}

impl Work<'_> {
    /// Takes the plans from the engine, or makes them.
    fn plans<P: Send + 'static>(
        &self,
        e: &mut Execution<'_>,
        make: impl Fn(&mut Cuda, &Key) -> Result<P, Error>,
        lines: impl Fn(&P) -> usize,
    ) -> Result<Runs<P>, Error> {
        let (cuda, mut cache) = e.device_and_plans::<Cuda>().ok_or(Error::Unsupported)?;
        let mut plans = Vec::new();
        let runs = self.lines.split(|batch| {
            let key = Key { batch, ..self.key };
            let plan: Lease<P> = cache.lease(key, || make(cuda, &key))?;
            let taken = lines(&plan);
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

/// Enqueues everything of the form that waits. `launched` tells whether a
/// launch may still be running.
///
/// # Safety
/// As for [`wait`]. The caller keeps `runs` until the work is complete.
unsafe fn enqueue(
    e: &mut Execution<'_>,
    work: &Work<'_>,
    runs: &Runs<Plan>,
    y: &Memory,
    launched: &mut bool,
) -> Result<(), Error> {
    // SAFETY: forwarded to the caller.
    unsafe { work.prepare(e, y) }?;
    // SAFETY: the lines of all launches are the elements of a compact tensor,
    // which both operands hold. The plans and their work areas are the only
    // other resources, and the caller keeps them.
    let submitted = unsafe {
        e.with_raw(Vec::new(), |scope| {
            for plan in &runs.plans {
                plan.bind(scope)?;
            }
            work.launch(scope, y, &runs.runs, |plan, from, to| {
                runs.plans[plan].launch(from, to)
            })
        })
    };
    // After an ordinary error the engine has waited until the stream was idle,
    // or it has enqueued nothing.
    *launched = matches!(submitted, Ok(()) | Err(Error::EngineBroken(_)));
    submitted?;
    // SAFETY: the launches wrote every element of the target.
    unsafe { work.finish(e, y) }
}
