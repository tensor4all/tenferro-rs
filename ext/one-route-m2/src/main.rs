//! Measurement M2 of #3454: one warm FFT of the one route against
//! `tenferro-fft` at `87032c7`. It describes, and has no threshold.
//!
//! ```text
//! cargo build --locked -j4 --release --manifest-path ext/one-route-m2/Cargo.toml
//! sbatch --gres=gpu:1 --ntasks=1 --cpus-per-task=1 --time=04:00:00 \
//!   --deadline=2027-01-03T23:59:00 --output=<raw data> --wrap '
//!     core=$(sed -n "s/^Cpus_allowed_list:[^0-9]*\([0-9]*\).*/\1/p" /proc/self/status)
//!     TENFERRO_CUDA_ALLOCATOR=<vmm|pool> taskset -c "$core" \
//!       ext/one-route-m2/target/release/cuda_submit_time'
//! ```
//!
//! It runs under the conditions of M1.
//!
//! Predeclared rules:
//! - Three cases: C64 with n = 1024 batch 1, n = 1024 batch 1024 and n = 2^20
//!   batch 1. Each call is one forward transform along axis 0, in place, with
//!   orthonormal scaling.
//! - Three arms: `wait` is `C2c`, `retire` is `Retiring(C2c)`, and `reference`
//!   is `FftExecutor::fft_in_place` at `87032c7`. The first two share an engine.
//!   The reference has its own on the same GPU. Both engines read
//!   `TENFERRO_CUDA_ALLOCATOR`.
//! - Every call starts with an idle stream. The submission time ends when the
//!   call returns, and the synchronised time when the stream is idle again.
//! - A sample is the median of each time over 101 calls on one tensor. Four
//!   transforms are the identity, so 101 of them equal one, and an arm that does
//!   nothing fails the comparison with the CPU, which is off the clock.
//! - A block is one sample of every arm and one A/A pair of the reference. The
//!   order of the arms goes through all six permutations, and the A/A pair comes
//!   first in every other block.
//! - `host.rs` of M1 says when the machine is quiet and when a block is rejected.
//!   A rejected block is printed all the same, and repeated.
//! - A case needs 30 valid blocks.
//!
//! What the arms do inside a call:
//! - `wait` enqueues the transform and the scaling, and waits for both.
//! - `retire` enqueues the same and does not wait.
//! - `reference` allocates a work area, enqueues the transform, waits for it,
//!   and enqueues the scaling, for which it does not wait. Its engine does not
//!   count that wait: `cuda/in_place.rs` has one for each call.
//!
//! The final wait of the one route is an op, and that of the reference a call of
//! its runtime. `IDLE` gives what each costs on an idle stream. Nothing is
//! subtracted.
//!
//! `--smoke` runs two blocks of each case on any host.

#[path = "../../../crates/tenferro-one-route-fft/examples/cuda_wait_or_retire/host.rs"]
mod host;
#[cfg(test)]
mod tests;

use std::{
    sync::{Arc, Mutex},
    thread,
    time::{Duration, Instant},
};

use host::{Block, Gpu, State};
use num_complex::Complex64;
use reference_fft::{FftExecutor, FftNorm, FftOptions};
use reference_gpu::cuda::{download_tensor, upload_tensor, CudaEngine};
use reference_tensor::TensorWrite;
use tenferro_core::{
    engine::{Engine, EngineTarget},
    layout::Layout,
    op::{apply, Call, Dims, Error, Input, Meta, Metas, Op, Shapes, Support, NO_INPUTS},
    target::TargetMeta,
    tensor::{DType, Tensor},
};
use tenferro_cpu::one_route::serial;
use tenferro_gpu::cuda::{
    cuda_devices,
    one_route::{self, CudaExt, DeviceStats},
    CudaDeviceId,
};
use tenferro_one_route_fft::{
    cuda::{cufft_version, plan_stats, Retiring},
    C2c, Direction, Normalisation,
};

const REFERENCE: &str = "87032c786a7ef05f03e3ffacdb7f90518b463217";
const GEOMETRIES: [[usize; 2]; 3] = [[1024, 1], [1024, 1024], [1 << 20, 1]];
/// One more than a multiple of four.
const CALLS: usize = 101;
const BLOCKS: usize = 30;
const FFT: C2c = C2c {
    axis: 0,
    direction: Direction::Forward,
    normalisation: Normalisation::Ortho,
};

/// How to read the table.
const HEADER: [&str; 3] = [
    "TABLE synchronised: compare the arms by this one; it covers the transform and the scaling",
    "TABLE submitted: not like for like; the reference returns after its wait for the transform, \
     with its scaling launched and not waited for",
    "TABLE submitted: `wait` returns after the wait for both, and `retire` waits for neither",
];

/// How often a machine that is not quiet is looked at, and for how long.
const LOOK: Duration = Duration::from_secs(30);
const PATIENCE: Duration = Duration::from_secs(3600);

type Failure = Box<dyn std::error::Error>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Arm {
    Wait,
    Retire,
    Reference,
}

const ORDERS: [[Arm; 3]; 6] = {
    use Arm::{Reference, Retire, Wait};
    [
        [Wait, Retire, Reference],
        [Reference, Retire, Wait],
        [Retire, Reference, Wait],
        [Wait, Reference, Retire],
        [Reference, Wait, Retire],
        [Retire, Wait, Reference],
    ]
};

/// Waits for the stream, and then reads the counters if there is a place.
#[derive(Debug)]
struct Idle(Option<Arc<Mutex<Option<DeviceStats>>>>);

impl Op for Idle {
    fn infer(&self, _: &mut Shapes, _: &[Meta], y: &mut Metas) -> Result<(), Error> {
        y.push(Meta::new(DType::F64, Dims::new(&[0])));
        Ok(())
    }

    fn support(&self, _: &EngineTarget, _: &[Meta], _: &[TargetMeta<'_>]) -> Support {
        Support::Native
    }

    fn run(&self, call: Call<'_>) -> Result<(), Error> {
        let (mut e, _, y) = call.open(self)?;
        e.wait()?;
        if let Some(stats) = &self.0 {
            *stats.lock().unwrap() = e.cuda().map(|cuda| cuda.stats());
        }
        let token = e.submission_token(&mut y[0])?;
        // SAFETY: there is no element.
        unsafe { y[0].finish_enqueued(token) }
    }
}

fn stats(gpu: &mut Engine) -> Result<DeviceStats, Failure> {
    let stats = Arc::new(Mutex::new(None));
    drop(apply(&Idle(Some(Arc::clone(&stats))), gpu, NO_INPUTS)?);
    let stats = stats.lock().unwrap().take();
    Ok(stats.ok_or("this is no CUDA engine")?)
}

fn idle(gpu: &mut Engine) -> Result<(), Failure> {
    apply(&Idle(None), gpu, NO_INPUTS)?;
    Ok(())
}

/// Both engines, on one GPU.
struct Engines {
    ours: Engine,
    theirs: CudaEngine,
    executor: FftExecutor,
}

/// Medians in seconds.
#[derive(Debug)]
struct Sample {
    submitted: f64,
    synchronised: f64,
}

/// Times `CALLS` calls. Each starts after the wait of the one before.
fn time(
    mut call: impl FnMut() -> Result<(), Failure>,
    mut idle: impl FnMut() -> Result<(), Failure>,
) -> Result<[f64; 2], Failure> {
    let (mut submitted, mut synchronised) = (Vec::new(), Vec::new());
    idle()?;
    for _ in 0..CALLS {
        let start = Instant::now();
        call()?;
        let returned = start.elapsed();
        idle()?;
        synchronised.push(start.elapsed().as_secs_f64());
        submitted.push(returned.as_secs_f64());
    }
    Ok([median(submitted), median(synchronised)])
}

/// The mean of the two middle values if their number is even.
fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    let middle = values.len() / 2;
    if values.len() % 2 == 1 {
        values[middle]
    } else {
        (values[middle - 1] + values[middle]) / 2.0
    }
}

impl Engines {
    /// Times one of our forms, whose calls must wait `waits` times each.
    fn ours<O: Op>(&mut self, op: &O, case: &Setup, waits: usize) -> Result<Sample, Failure> {
        let mut y = Some(tensor(case.dims, &case.x)?.to_device(&mut self.ours)?);
        let before = stats(&mut self.ours)?.barriers;
        let gpu = Mutex::new(&mut self.ours);
        let [submitted, synchronised] = time(
            || {
                let x = y.take().ok_or("a call failed")?;
                y = Some(apply(op, &mut gpu.lock().unwrap(), [Input::from(x)])?);
                Ok(())
            },
            || idle(&mut gpu.lock().unwrap()),
        )?;
        let barriers = stats(&mut self.ours)?.barriers - before;
        // `time` waits once more than it calls, and so does the last look.
        if barriers != (waits * CALLS + CALLS + 2) as u64 {
            return Err(format!("{op:?} is not what it says: {barriers} barriers").into());
        }
        let y = y.ok_or("a call failed")?.to_host(&mut self.ours)?;
        case.check(y.map()?.host::<Complex64>()?.data())?;
        Ok(Sample {
            submitted,
            synchronised,
        })
    }

    fn reference(&mut self, case: &Setup) -> Result<Sample, Failure> {
        let x = reference_tensor::Tensor::from_vec_col_major(case.dims.to_vec(), case.x.clone())?;
        let runtime = self.theirs.runtime().clone();
        let mut y = upload_tensor(&runtime, &x)?;
        let options = FftOptions::default().axis(0).norm(FftNorm::Ortho);
        let (executor, engine) = (&mut self.executor, &mut self.theirs);
        let [submitted, synchronised] = time(
            || Ok(executor.fft_in_place(TensorWrite::from_tensor(&mut y), &options, engine)?),
            || Ok(runtime.synchronize()?),
        )?;
        case.check(download_tensor(&runtime, &y)?.as_slice::<Complex64>()?)?;
        Ok(Sample {
            submitted,
            synchronised,
        })
    }

    fn sample(&mut self, arm: Arm, case: &Setup) -> Result<Sample, Failure> {
        match arm {
            Arm::Wait => self.ours(&FFT, case, 1),
            Arm::Retire => self.ours(&Retiring(FFT), case, 0),
            Arm::Reference => self.reference(case),
        }
    }

    /// What the final wait of each engine costs on an idle stream.
    fn idle(&mut self) -> Result<[f64; 2], Failure> {
        let nothing = || Ok(());
        let (ours, theirs) = (&mut self.ours, self.theirs.runtime());
        let [_, ours] = time(nothing, || idle(ours))?;
        let [_, theirs] = time(nothing, || Ok(theirs.synchronize()?))?;
        Ok([ours, theirs])
    }
}

/// One case, with what its calls must give.
struct Setup {
    dims: [usize; 2],
    x: Vec<Complex64>,
    expected: Vec<Complex64>,
}

fn tensor(dims: [usize; 2], values: &[Complex64]) -> Result<Tensor, Failure> {
    let values = hostbuf::Buffer::from(values.to_vec());
    let made = Tensor::from_host_buffer(Layout::compact(&dims)?, values);
    Ok(made.map_err(|(error, _)| error)?.into_dyn())
}

impl Setup {
    fn new(dims: [usize; 2]) -> Result<Self, Failure> {
        // Bounded values that differ in every lane.
        let part = |index: usize| (index as f64 * 0.7).sin();
        let x: Vec<Complex64> = (0..dims[0] * dims[1])
            .map(|index| Complex64::new(part(index), part(3 * index + 1)))
            .collect();
        let y = apply(&FFT, &mut serial(), [Input::from(tensor(dims, &x)?)])?;
        let expected = y.map()?.host::<Complex64>()?.data().to_vec();
        Ok(Self { dims, x, expected })
    }

    fn check(&self, y: &[Complex64]) -> Result<(), Failure> {
        let size = |v: &Complex64| v.re.abs().max(v.im.abs());
        let largest = self.expected.iter().map(size).fold(1.0, f64::max);
        let pairs = y.iter().zip(&self.expected);
        // A NaN must not pass, so this counts what is close.
        let close = pairs.filter(|(y, e)| size(&(**y - **e)) <= 1e-10 * largest);
        if y.len() != self.expected.len() || close.count() != self.expected.len() {
            return Err("the values differ from the CPU".into());
        }
        Ok(())
    }
}

/// A smoke run also works where the state cannot be read.
fn state(smoke: bool) -> Result<State, Failure> {
    match State::read() {
        Err(error) if smoke => {
            println!("STATE unknown: {error}");
            Ok(State::default())
        }
        state => Ok(state?),
    }
}

fn gpu_state(smoke: bool) -> Result<Gpu, Failure> {
    match Gpu::read() {
        Err(error) if smoke => {
            println!("GPU unknown: {error}");
            Ok(Gpu::default())
        }
        gpu => Ok(gpu?),
    }
}

/// Waits until the machine is quiet. Returns when it began to look for the last
/// time, and what it saw.
fn quiet(smoke: bool) -> Result<(Instant, State), Failure> {
    let start = Instant::now();
    loop {
        let look = Instant::now();
        let state = state(smoke)?;
        if let Some(job) = state.needed_by() {
            return Err(format!("STOPPED: others go first: {job:?}").into());
        }
        let Some(reason) = state.violation() else {
            return Ok((look, state));
        };
        if smoke {
            println!("SMOKE the machine is not quiet: {reason}");
            return Ok((look, state));
        }
        if start.elapsed() >= PATIENCE {
            return Err(format!("STOPPED: the machine is not quiet: {reason}").into());
        }
        println!("WAIT {reason}; {state:?}");
        thread::sleep(LOOK);
    }
}

/// The valid blocks of one case: the three arms in the order of [`Arm`], and
/// the control.
type Taken = ([Sample; 3], [Sample; 2]);

fn measure(
    engines: &mut Engines,
    case: &Setup,
    smoke: bool,
    memory: Duration,
) -> Result<Vec<Taken>, Failure> {
    let wanted = if smoke { 2 } else { BLOCKS };
    let name = case.dims;
    let mut blocks: Vec<Taken> = Vec::new();
    for attempt in 1..=3 * wanted {
        // A rejected block is repeated in its own order.
        let order = ORDERS[blocks.len() % ORDERS.len()];
        let control_first = blocks.len() % 2 == 1;
        let control = [Arm::Reference; 2];
        let arms = if control_first {
            [&control[..], &order].concat()
        } else {
            [&order[..], &control].concat()
        };
        let (start, before) = quiet(smoke)?;
        let mut gpus = vec![before.gpu.clone()];
        let mut taken = Vec::new();
        for (index, arm) in arms.into_iter().enumerate() {
            if index > 0 {
                gpus.push(gpu_state(smoke)?);
            }
            taken.push((arm, engines.sample(arm, case)?));
        }
        // The load and the jobs come before the GPU here.
        let after = state(smoke)?;
        gpus.push(after.gpu.clone());
        let block = Block {
            before,
            gpus,
            after,
            lasted: start.elapsed(),
        };
        let rejected = block.rejection(memory);
        println!(
            "RAW case={name:?} attempt={attempt} control_first={control_first} \
             rejected={rejected:?} in_order={taken:?} {block:?}"
        );
        if rejected.is_none() || smoke {
            let late = taken.split_off(if control_first { 2 } else { 3 });
            let (control, mut arms) = if control_first {
                (taken, late)
            } else {
                (late, taken)
            };
            arms.sort_by_key(|(arm, _)| *arm as usize);
            blocks.push((samples(arms)?, samples(control)?));
        }
        if blocks.len() == wanted {
            return Ok(blocks);
        }
    }
    Err(format!("{name:?}: too many rejected blocks").into())
}

fn samples<const N: usize>(taken: Vec<(Arm, Sample)>) -> Result<[Sample; N], Failure> {
    let samples: Vec<Sample> = taken.into_iter().map(|(_, sample)| sample).collect();
    Ok(samples.try_into().map_err(|_| "a sample is missing")?)
}

/// The medians over the blocks, and those of the ratios within a block.
fn summary(name: [usize; 2], blocks: &[Taken]) -> Vec<String> {
    let over = |value: &dyn Fn(&Taken) -> f64| median(blocks.iter().map(value).collect());
    type Time = (&'static str, fn(&Sample) -> f64);
    let times: [Time; 2] = [
        ("submitted", |sample| sample.submitted),
        ("synchronised", |sample| sample.synchronised),
    ];
    let lines = times.map(|(kind, of)| {
        let us = |arm: Arm| over(&|(arms, _)| of(&arms[arm as usize]) * 1e6);
        let ratio = |arm: Arm| {
            over(&|(arms, _)| of(&arms[arm as usize]) / of(&arms[Arm::Reference as usize]))
        };
        // The largest one, because there may be few blocks.
        let changes = blocks
            .iter()
            .map(|(_, [first, second])| (of(second) / of(first) - 1.0).abs());
        format!(
            "SUMMARY case={name:?} time={kind} us wait={:.3} retire={:.3} reference={:.3} \
             of_reference wait={:.4} retire={:.4} largest_change_of_control={:.4}",
            us(Arm::Wait),
            us(Arm::Retire),
            us(Arm::Reference),
            ratio(Arm::Wait),
            ratio(Arm::Retire),
            changes.fold(0.0, f64::max)
        )
    });
    lines.into()
}

fn main() -> Result<(), Failure> {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let smoke = match arguments.iter().map(String::as_str).collect::<Vec<_>>()[..] {
        [] => false,
        ["--smoke"] => true,
        _ => return Err(format!("unknown arguments {arguments:?}").into()),
    };
    let cores = host::cores()?;
    if !smoke && !host::is_pinned(&cores) {
        return Err(format!("this process is not pinned to one core: {cores}").into());
    }
    let memory = match host::job_memory() {
        Err(error) if smoke => {
            println!("SLURM unknown: {error}");
            Duration::MAX
        }
        memory => memory?,
    };
    let (_, start) = quiet(smoke)?;
    let mut engines = Engines {
        ours: one_route::open(CudaDeviceId::from_ordinal(0))?,
        theirs: CudaEngine::open(reference_gpu::cuda::CudaDeviceId::from_ordinal(0))?,
        executor: FftExecutor::default(),
    };
    let git = |arguments: &[&str]| host::output("git", arguments).unwrap_or_else(|error| error);
    println!("CHECKOUT {}", git(&["rev-parse", "HEAD"]));
    println!("CHANGES {:?}", git(&["status", "--porcelain"]));
    println!("REFERENCE tenferro-fft {REFERENCE}");
    println!(
        "GPU {:?}; {}",
        cuda_devices()?[0],
        host::smi("--query-gpu=name,uuid,driver_version").unwrap_or_else(|error| error)
    );
    println!("CUFFT {}", cufft_version()?);
    println!("ENGINE ours {:?}", stats(&mut engines.ours)?);
    println!("ENGINE reference {:?}", engines.theirs.runtime().stats()?);
    println!("HOST core={cores} job_memory={memory:?} {start:?}");
    println!("RULES calls={CALLS} blocks={BLOCKS} load={}", host::LOAD);
    // Every sample checks the first two.
    println!("WAITS in a call: wait=1 retire=0 (counted) reference=1 (read in its source)");

    let mut table = Vec::new();
    for dims in GEOMETRIES {
        let case = Setup::new(dims)?;
        // Makes the plans and loads the kernels.
        for arm in ORDERS[0].into_iter().chain(ORDERS[1]) {
            engines.sample(arm, &case)?;
        }
        let [ours, theirs] = engines.idle()?;
        println!(
            "IDLE case={dims:?} us ours={:.3} reference={:.3}",
            ours * 1e6,
            theirs * 1e6
        );
        let made = plan_stats();
        let blocks = measure(&mut engines, &case, smoke, memory)?;
        if plan_stats() != made {
            return Err(format!("{dims:?}: a plan was made or destroyed on the clock").into());
        }
        table.extend(summary(dims, &blocks));
    }
    HEADER.iter().for_each(|line| println!("{line}"));
    table.iter().for_each(|line| println!("{line}"));
    if smoke {
        println!("SMOKE these numbers mean nothing");
    }
    Ok(())
}
