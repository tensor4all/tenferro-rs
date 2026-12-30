//! Measurement M1 of #3454: does the cuFFT kernel wait, or retire its plans?
//!
//! ```text
//! cargo build --locked -j4 --release -p tenferro-one-route-fft --features cuda \
//!   --example cuda_wait_or_retire
//! sbatch --gres=gpu:1 --ntasks=1 --cpus-per-task=1 --time=04:00:00 \
//!   --deadline=2027-01-03T23:59:00 --output=<raw data> --wrap '
//!     core=$(sed -n "s/^Cpus_allowed_list:[^0-9]*\([0-9]*\).*/\1/p" /proc/self/status)
//!     TENFERRO_CUDA_ALLOCATOR=<vmm|pool> taskset -c "$core" \
//!       target/release/examples/cuda_wait_or_retire'
//! ```
//!
//! The deadline is the end of the window that the owner of the machine gave, and
//! `core` the first one that Slurm gave to the job. Before that, the head needs
//! its audit and all device tests. The decision goes to the owner before one of
//! the forms is deleted.
//!
//! Predeclared rules:
//! - Six cases: C64 with n = 1024 batch 1, n = 1024 batch 1024 and n = 2^20
//!   batch 1, each alone and with one `Combine` after every FFT.
//! - A chain is 101 dependent forward transforms in place, with orthonormal
//!   scaling. Four of them are the identity, so 100 would return the input, and
//!   an arm that does nothing would pass the comparison of a case alone. 101
//!   equal one transform.
//! - The arms differ only in the op: `C2c` waits, `Retiring` does not. They share
//!   engine, stream, plans, input and coefficients, and in both a submission
//!   keeps shares of its plans.
//! - A sample is the wall time of `--chains` chains (default 1), each with its
//!   final synchronisation. The host time per call excludes that.
//! - The values of every chain are compared with the CPU off the clock.
//! - A block is one A/B pair and one A/A pair of the form that waits. Order
//!   within and between the pairs alternates over four blocks.
//! - The machine is quiet if no other process is on the GPU, the 1-minute load
//!   is at most 2, no job of another user runs on the node, and the GPU is not
//!   throttled: no hardware slowdown, thermal slowdown by hardware or software,
//!   or power brake. Every block waits for that, up to an hour.
//! - The load is read first after a block, the jobs of Slurm next. The reasons
//!   for lower clocks and the configured power cap are read before the first
//!   arm, between the arms, and after the last one.
//! - A block is rejected if the machine is not quiet right after it, if any job
//!   started on the node during it, even one that has ended, if one of the
//!   readings says that the GPU is throttled, or if the power cap differs
//!   between two of them. It is printed all the same, and repeated.
//! - Jobs on the node count whatever their partition, also a hidden one. One
//!   that started during a block and was requeued before its end is not noticed,
//!   because Slurm then shows it as a job that waits.
//! - Others go first: if a job of another user waits for the resources of this
//!   one, this one ends without a decision.
//! - Clocks, all reasons for lower clocks, power, governor and boost are logged.
//!   Nothing changes them.
//! - A case needs 30 valid blocks. `decision.rs` holds the rule.
//! - It refuses to run if it is not pinned to one core.
//!
//! `--smoke` runs two blocks of each case on any host and decides nothing.

mod decision;
mod host;

use std::{
    sync::{Arc, Mutex},
    thread,
    time::{Duration, Instant},
};

use decision::{decide, median, Decision, Samples, PAIRS};
use host::{Block, Gpu, State};
use num_complex::Complex64;
use tenferro_core::{
    engine::{Engine, EngineTarget},
    layout::Layout,
    op::{
        apply, run_into_with_modes, Call, Combine, Dims, Error, Input, Meta, Metas, Op, Shapes,
        Support, NO_INPUTS,
    },
    target::{Coeff, TargetMeta, TargetMode},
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

const GEOMETRIES: [[usize; 2]; 3] = [[1024, 1], [1024, 1024], [1 << 20, 1]];
/// One more than a multiple of four, which would be the identity.
const CALLS: usize = 101;
const _: () = assert!(CALLS % 4 == 1);
const WAITING: C2c = C2c {
    axis: 0,
    direction: Direction::Forward,
    normalisation: Normalisation::Ortho,
};
/// `y = ALPHA * reference + BETA * y` keeps the values bounded.
const ALPHA: f64 = 0.5;
const BETA: f64 = 0.5;

/// How often a machine that is not quiet is looked at, and for how long.
const LOOK: Duration = Duration::from_secs(30);
const PATIENCE: Duration = Duration::from_secs(3600);

type Failure = Box<dyn std::error::Error>;

/// Waits for the stream if `wait`, and then reads the counters.
#[derive(Debug)]
struct Probe {
    wait: bool,
    stats: Arc<Mutex<Option<DeviceStats>>>,
}

impl Op for Probe {
    fn infer(&self, _: &mut Shapes, _: &[Meta], y: &mut Metas) -> Result<(), Error> {
        y.push(Meta::new(DType::F64, Dims::new(&[0])));
        Ok(())
    }

    fn support(&self, _: &EngineTarget, _: &[Meta], _: &[TargetMeta<'_>]) -> Support {
        Support::Native
    }

    fn run(&self, call: Call<'_>) -> Result<(), Error> {
        let (mut e, _, y) = call.open(self)?;
        if self.wait {
            e.wait()?;
        }
        *self.stats.lock().unwrap() = e.cuda().map(|cuda| cuda.stats());
        let token = e.submission_token(&mut y[0])?;
        // SAFETY: there is no element.
        unsafe { y[0].finish_enqueued(token) }
    }
}

fn probe(gpu: &mut Engine, wait: bool) -> Result<DeviceStats, Failure> {
    let stats = Arc::new(Mutex::new(None));
    let op = Probe {
        wait,
        stats: Arc::clone(&stats),
    };
    drop(apply(&op, gpu, NO_INPUTS)?);
    let stats = stats.lock().unwrap().take();
    Ok(stats.ok_or("this is no CUDA engine")?)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Arm {
    Wait,
    Retire,
}

/// One case on the device, with what its chain must give.
struct Setup {
    combines: bool,
    x: Tensor,
    reference: Tensor,
    expected: Tensor,
}

fn chain<O: Op>(
    op: &O,
    engine: &mut Engine,
    mut y: Tensor,
    combined: Option<&Tensor>,
) -> Result<Tensor, Error> {
    let mode = TargetMode::Combine {
        alpha: Coeff::real(ALPHA),
        beta: Coeff::real(BETA),
    };
    for _ in 0..CALLS {
        y = apply(op, engine, [Input::from(y)])?;
        if let Some(reference) = combined {
            let out = std::slice::from_mut(&mut y);
            run_into_with_modes(&Combine, engine, [reference], out, &[mode])?;
        }
    }
    Ok(y)
}

/// Bounded values that differ in every lane.
fn wave(dims: [usize; 2], factor: f64) -> Result<Tensor, Failure> {
    let part = |index: usize| (index as f64 * factor).sin();
    let values: Vec<Complex64> = (0..dims[0] * dims[1])
        .map(|index| Complex64::new(part(index), part(3 * index + 1)))
        .collect();
    let layout = Layout::compact(&dims)?;
    let made = Tensor::from_host_buffer(layout, hostbuf::Buffer::from(values));
    Ok(made.map_err(|(error, _)| error)?.into_dyn())
}

impl Setup {
    fn new(gpu: &mut Engine, dims: [usize; 2], combines: bool) -> Result<Self, Failure> {
        let (x, reference) = (wave(dims, 0.7)?, wave(dims, 0.3)?);
        let combined = combines.then_some(&reference);
        let mut cpu = serial();
        let start = apply(&Combine, &mut cpu, [&x])?;
        let expected = chain(&WAITING, &mut cpu, start, combined)?;
        Ok(Self {
            combines,
            x: x.to_device(gpu)?,
            reference: reference.to_device(gpu)?,
            expected,
        })
    }

    /// Runs one sample: wall seconds, host seconds per call, and the counters
    /// before and after.
    fn sample(&self, gpu: &mut Engine, arm: Arm, chains: usize) -> Result<Sample, Failure> {
        let (mut wall, mut host) = (0.0, 0.0);
        let mut counters = [0; 5];
        for _ in 0..chains {
            let y = apply(&Combine, gpu, [&self.x])?;
            let before = probe(gpu, true)?;
            let combined = self.combines.then_some(&self.reference);
            let start = Instant::now();
            let y = match arm {
                Arm::Wait => chain(&WAITING, gpu, y, combined),
                Arm::Retire => chain(&Retiring(WAITING), gpu, y, combined),
            }?;
            let submitted = start.elapsed();
            let after = probe(gpu, true)?;
            wall += start.elapsed().as_secs_f64();
            host += submitted.as_secs_f64() / (CALLS * chains) as f64;
            let change = activity(&after).into_iter().zip(activity(&before));
            for (sum, (after, before)) in counters.iter_mut().zip(change) {
                *sum += after - before;
            }
            self.check(&y.to_host(gpu)?)?;
        }
        let sample = Sample {
            wall,
            host,
            counters,
        };
        // The final synchronisation is one barrier of each chain.
        let waits = if arm == Arm::Wait { CALLS } else { 0 };
        if sample.counters[0] != (chains * (waits + 1)) as u64 {
            return Err(format!("{arm:?} is not what it says: {sample:?}").into());
        }
        Ok(sample)
    }

    fn check(&self, y: &Tensor) -> Result<(), Failure> {
        let (y, expected) = (y.map()?, self.expected.map()?);
        let expected = expected.host::<Complex64>()?.data();
        let y = y.host::<Complex64>()?.data();
        let size = |v: &Complex64| v.re.abs().max(v.im.abs());
        let largest = expected.iter().map(size).fold(1.0, f64::max);
        let pairs = y.iter().zip(expected);
        // A NaN must not pass, so this counts what is close.
        let close = pairs.filter(|(y, e)| size(&(**y - **e)) <= 1e-10 * largest);
        if y.len() != expected.len() || close.count() != expected.len() {
            return Err("the values differ from the reference".into());
        }
        Ok(())
    }
}

#[derive(Debug)]
struct Sample {
    wall: f64,
    host: f64,
    counters: [u64; 5],
}

/// Barriers, host waits, polls under pressure, copies between engines, and
/// launches of catalogue kernels.
fn activity(stats: &DeviceStats) -> [u64; 5] {
    [
        stats.barriers,
        stats.host_waits,
        stats.pressure_polls,
        stats.direct_copies + stats.staged_copies,
        stats.launches,
    ]
}

struct Options {
    smoke: bool,
    chains: usize,
}

fn options() -> Result<Options, Failure> {
    let mut options = Options {
        smoke: false,
        chains: 1,
    };
    let mut arguments = std::env::args().skip(1);
    while let Some(argument) = arguments.next() {
        match argument.as_str() {
            "--smoke" => options.smoke = true,
            "--chains" => {
                let chains = arguments.next().ok_or("--chains needs a number")?;
                options.chains = chains.parse::<usize>()?.max(1);
            }
            other => return Err(format!("unknown argument {other}").into()),
        }
    }
    Ok(options)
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

/// The samples of the valid blocks of one case. The host time is reported and
/// decides nothing.
fn measure(
    gpu: &mut Engine,
    name: &str,
    setup: &Setup,
    run: &Options,
    memory: Duration,
) -> Result<Samples, Failure> {
    use Arm::{Retire, Wait};
    let blocks = if run.smoke { 2 } else { PAIRS };
    let mut samples = Samples::default();
    let mut hosts = (Vec::new(), Vec::new());
    let mut attempts = 0;
    while samples.wait.len() < blocks {
        if attempts == 3 * blocks {
            return Err(format!("{name}: too many rejected blocks").into());
        }
        attempts += 1;
        // A rejected block is repeated in its own order.
        let (order, control_first) = match samples.wait.len() % 4 {
            0 => ([Wait, Retire], false),
            1 => ([Retire, Wait], true),
            2 => ([Wait, Retire], true),
            _ => ([Retire, Wait], false),
        };
        let arms = if control_first {
            [Wait, Wait, order[0], order[1]]
        } else {
            [order[0], order[1], Wait, Wait]
        };
        let (start, before) = quiet(run.smoke)?;
        let mut gpus = vec![before.gpu.clone()];
        let mut taken = Vec::new();
        for (index, arm) in arms.into_iter().enumerate() {
            if index > 0 {
                gpus.push(gpu_state(run.smoke)?);
            }
            taken.push(setup.sample(gpu, arm, run.chains)?);
        }
        // The load and the jobs come before the GPU here.
        let after = state(run.smoke)?;
        gpus.push(after.gpu.clone());
        let block = Block {
            before,
            gpus,
            after,
            lasted: start.elapsed(),
        };
        let taken = <[Sample; 4]>::try_from(taken).map_err(|_| "a sample is missing")?;
        let ([one, two], control) = match (taken, control_first) {
            ([first, second, one, two], true) => ([one, two], [first, second]),
            ([one, two, first, second], false) => ([one, two], [first, second]),
        };
        let (wait, retire) = if order[0] == Wait {
            (one, two)
        } else {
            (two, one)
        };
        let rejected = block.rejection(memory);
        println!(
            "RAW case={name} attempt={attempts} order={order:?} control_first={control_first} \
             rejected={rejected:?} wait={wait:?} retire={retire:?} control={control:?} {block:?}"
        );
        if rejected.is_none() || run.smoke {
            samples.wait.push(wait.wall);
            samples.retire.push(retire.wall);
            samples.first.push(control[0].wall);
            samples.second.push(control[1].wall);
            hosts.0.push(wait.host);
            hosts.1.push(retire.host);
        }
    }
    let (wait, retire) = (median(hosts.0) * 1e6, median(hosts.1) * 1e6);
    println!("SUBMISSION case={name} us_per_call wait={wait:.3} retire={retire:.3}");
    Ok(samples)
}

fn main() -> Result<(), Failure> {
    let run = options()?;
    let cores = host::cores()?;
    if !run.smoke && !host::is_pinned(&cores) {
        return Err(format!("this process is not pinned to one core: {cores}").into());
    }
    let memory = match host::job_memory() {
        Err(error) if run.smoke => {
            println!("SLURM unknown: {error}");
            Duration::MAX
        }
        memory => memory?,
    };
    let (_, start) = quiet(run.smoke)?;
    let mut gpu = one_route::open(CudaDeviceId::from_ordinal(0))?;
    let git = |arguments: &[&str]| host::output("git", arguments).unwrap_or_else(|error| error);
    println!("CHECKOUT {}", git(&["rev-parse", "HEAD"]));
    println!("CHANGES {:?}", git(&["status", "--porcelain"]));
    println!("ARMS wait={WAITING:?} retire={:?}", Retiring(WAITING));
    println!(
        "GPU {:?}; {}",
        cuda_devices()?[0],
        host::smi("--query-gpu=name,uuid,driver_version").unwrap_or_else(|error| error)
    );
    println!("CUFFT {}", cufft_version()?);
    println!("ENGINE {:?}", probe(&mut gpu, true)?);
    println!("HOST core={cores} job_memory={memory:?} {start:?}");
    println!(
        "RULES calls={CALLS} chains={} pairs={PAIRS} alpha={ALPHA} beta={BETA} gain={} noise={} load={}",
        run.chains,
        decision::GAIN,
        decision::NOISE,
        host::LOAD
    );

    let mut cases = Vec::new();
    let mut table = Vec::new();
    for dims in GEOMETRIES {
        for combines in [false, true] {
            let kind = if combines { "combine" } else { "alone" };
            let name = format!("n{}b{}-{kind}", dims[0], dims[1]);
            let setup = Setup::new(&mut gpu, dims, combines)?;
            // Makes the plans and loads the kernels.
            for arm in [Arm::Wait, Arm::Retire, Arm::Wait, Arm::Retire] {
                setup.sample(&mut gpu, arm, 1)?;
            }
            let made = plan_stats();
            let samples = measure(&mut gpu, &name, &setup, &run, memory)?;
            if plan_stats() != made {
                return Err(format!("{name}: a plan was made or destroyed on the clock").into());
            }
            println!("COUNTERS case={name} {:?}", probe(&mut gpu, true)?);
            if run.smoke {
                continue;
            }
            let case = samples.evaluate()?;
            table.push(format!(
                "SUMMARY case={name} speedup={:.4} band={:.4} outcome={:?}",
                case.speedup,
                case.band,
                case.outcome()
            ));
            cases.push(case);
        }
    }
    table.iter().for_each(|line| println!("{line}"));
    if run.smoke {
        println!("SMOKE nothing is decided");
        return Ok(());
    }
    let decision = decide(&cases, 2 * GEOMETRIES.len());
    println!(
        "DECISION {}",
        match decision {
            Decision::Retire => "the plans are retired",
            Decision::Wait => "the kernel keeps its wait",
            Decision::Repeat => "none: repeat the unstable cases",
        }
    );
    Ok(())
}
