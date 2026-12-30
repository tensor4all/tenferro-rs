//! What the machine does around a block. All of it is read off the clock, and
//! no setting is changed.

use std::{fs, process::Command, time::Duration};

/// Largest 1-minute load around a block.
pub const LOAD: f64 = 2.0;

/// The bits of NVML that reject a block, with their names. An idle GPU (`0x1`),
/// the setting of the application clocks (`0x2`), and an active software power
/// cap (`0x4`) are other bits: they are logged and reject nothing.
pub const THROTTLED: [(u64, &str); 4] = [
    (0x08, "hardware slowdown"),
    (0x20, "software thermal slowdown"),
    (0x40, "hardware thermal slowdown"),
    (0x80, "hardware power brake"),
];

/// What `nvidia-smi` said about the GPU at one moment.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Gpu {
    /// The mask of the active reasons for lower clocks.
    pub reasons: u64,
    /// The configured software power cap in watts.
    pub cap: f64,
    /// Clocks, performance state, power, temperature and use, as printed.
    pub rest: String,
}

impl Gpu {
    /// Asks `nvidia-smi` about the GPU that this process sees first.
    ///
    /// # Errors
    ///
    /// Returns a message if `nvidia-smi` cannot be started or exits with a
    /// failure, or if its output is invalid for [`Gpu::parse`].
    pub fn read() -> Result<Self, String> {
        Self::parse(&smi(
            "--query-gpu=clocks_throttle_reasons.active,power.limit,clocks.sm,clocks.mem,\
             pstate,power.draw,temperature.gpu,utilization.gpu",
        )?)
    }

    /// Reads a line such as `0x0000000000000001, 300.00 W, 210 MHz`.
    ///
    /// # Errors
    ///
    /// Returns a message with the line if the input is missing one of the three
    /// fields, the `0x` before the reasons or the unit `W` after the power cap, or
    /// if the reasons are no hexadecimal `u64` or the power cap is no number.
    pub fn parse(line: &str) -> Result<Self, String> {
        let wrong = || format!("no reasons and power cap: {line}");
        let mut parts = line.splitn(3, ',').map(str::trim);
        let mut part = || parts.next().ok_or_else(wrong);
        let (reasons, cap, rest) = (part()?, part()?, part()?);
        let reasons = reasons.strip_prefix("0x").ok_or_else(wrong)?;
        let cap = cap.strip_suffix(" W").ok_or_else(wrong)?;
        Ok(Self {
            reasons: u64::from_str_radix(reasons, 16).map_err(|_| wrong())?,
            cap: cap.parse().map_err(|_| wrong())?,
            rest: rest.to_owned(),
        })
    }

    /// The active reasons that reject a block.
    pub fn throttled(&self) -> Option<String> {
        let active = THROTTLED.iter().filter(|(bit, _)| self.reasons & bit != 0);
        let names: Vec<&str> = active.map(|(_, name)| *name).collect();
        (!names.is_empty()).then(|| format!("the GPU is throttled: {}", names.join(", ")))
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Stage {
    /// It does not run yet, for this reason.
    Waits(String),
    Runs,
    Ended,
}

/// A job of Slurm.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Job {
    pub id: String,
    /// Whether the user of this job owns it.
    pub own: bool,
    pub stage: Stage,
    /// When it started, as printed.
    pub start: String,
}

/// What `nvidia-smi`, Slurm and the kernel said at one moment.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct State {
    pub load: f64,
    /// All other jobs on this node, with those that ended a short while ago, and
    /// those that wait in the partition of this one.
    pub jobs: Vec<Job>,
    pub gpu: Gpu,
    /// Processes on the GPU besides this one.
    pub others: Vec<u32>,
    pub governor: String,
    pub boost: String,
}

impl State {
    /// Reads the load first and the jobs second, so that no question to the GPU
    /// comes between them and the end of a block.
    ///
    /// # Errors
    ///
    /// Returns a message if
    ///
    /// - `/proc/loadavg` or `/proc/self/status` cannot be read, or is missing the
    ///   load or the list of cores;
    /// - this process is not in a Slurm job, so that `SLURM_JOB_ID`,
    ///   `SLURM_JOB_USER`, `SLURMD_NODENAME` or `SLURM_JOB_PARTITION` is unset;
    /// - `squeue` or `nvidia-smi` cannot be started or exits with a failure, or
    ///   its output is invalid for [`other_jobs`], [`Gpu::parse`] or [`others`].
    ///
    /// A governor or boost setting that cannot be read is `unknown`, not an error.
    pub fn read() -> Result<Self, String> {
        let load = load(&read("/proc/loadavg")?)?;
        let jobs = jobs()?;
        let core = cores()?;
        let core = core.split(['-', ',']).next().unwrap_or("0").to_owned();
        let cpu = "/sys/devices/system/cpu";
        let governor = format!("{cpu}/cpu{core}/cpufreq/scaling_governor");
        Ok(Self {
            load,
            jobs,
            gpu: Gpu::read()?,
            others: others(&smi("--query-compute-apps=pid")?, std::process::id())?,
            governor: setting(&governor),
            boost: setting(&format!("{cpu}/cpufreq/boost")),
        })
    }

    /// Why no block may start now, and why one that ends now does not count.
    pub fn violation(&self) -> Option<String> {
        let mut jobs = self.jobs.iter();
        if !self.others.is_empty() {
            Some(format!("other processes on the GPU: {:?}", self.others))
        } else if self.load > LOAD {
            Some(format!("the load is {}, more than {LOAD}", self.load))
        } else if let Some(job) = jobs.find(|job| !job.own && job.stage == Stage::Runs) {
            Some(format!("another user runs {job:?}"))
        } else {
            self.gpu.throttled()
        }
    }

    /// A job of another user that waits for what this one holds. Waiting would
    /// not help it, so this one has to end.
    pub fn needed_by(&self) -> Option<&Job> {
        self.jobs.iter().find(|job| match &job.stage {
            Stage::Waits(reason) => !job.own && ["Resources", "Priority"].contains(&&**reason),
            _ => false,
        })
    }

    /// A job on this node, of any user, that started after `before` was read,
    /// even if it has ended.
    pub fn started_since(&self, before: &Self) -> Option<&Job> {
        let started = |job: &&Job| !matches!(job.stage, Stage::Waits(_));
        self.jobs.iter().filter(started).find(|job| {
            let mut known = before.jobs.iter().filter(started);
            // A job that is started again keeps its number.
            !known.any(|known| (&known.id, &known.start) == (&job.id, &job.start))
        })
    }
}

/// What was read around and within one block.
#[derive(Debug)]
pub struct Block {
    pub before: State,
    /// The GPU before the first arm, between the arms, and after the last one.
    pub gpus: Vec<Gpu>,
    pub after: State,
    /// From the start of `before` to the end of `after`.
    pub lasted: Duration,
}

impl Block {
    /// Why the block does not count. Slurm shows ended jobs for `memory`.
    pub fn rejection(&self, memory: Duration) -> Option<String> {
        let changed = |pair: &&[Gpu]| pair[0].cap != pair[1].cap;
        if let Some(reason) = self.after.violation() {
            Some(reason)
        } else if let Some(job) = self.after.started_since(&self.before) {
            Some(format!("started during the block: {job:?}"))
        } else if self.lasted >= memory {
            Some(format!("Slurm forgets jobs within {:?}", self.lasted))
        } else if let Some(reason) = self.gpus.iter().find_map(Gpu::throttled) {
            Some(reason)
        } else {
            let pair = self.gpus.windows(2).find(changed)?;
            let (one, two) = (pair[0].cap, pair[1].cap);
            Some(format!("the power cap changed from {one} W to {two} W"))
        }
    }
}

/// Whether a list of cores, such as `3` or `0-7,16`, is a single one.
pub fn is_pinned(cores: &str) -> bool {
    !cores.is_empty() && !cores.contains(['-', ','])
}

/// Asks Slurm for all jobs but this one. Fails outside of a job.
///
/// Slurm shows one record per job, with its present state. So this does not see
/// that a job ran if it started on this node during a block and was requeued
/// before the end of it: it waits again, without a node, as if it had never
/// started. Once it has started again, its new start gives it away.
fn jobs() -> Result<Vec<Job>, String> {
    let of = |name: &str| std::env::var(name).map_err(|_| format!("no Slurm job: {name} is unset"));
    let (id, user) = (of("SLURM_JOB_ID")?, of("SLURM_JOB_USER")?);
    let (node, partition) = (of("SLURMD_NODENAME")?, of("SLURM_JOB_PARTITION")?);
    let [here, waiting] = questions(&node, &partition);
    let (here, waiting) = (output("squeue", &here)?, output("squeue", &waiting)?);
    other_jobs(&format!("{here}\n{waiting}"), &id, &user)
}

/// The arguments of `squeue` for the jobs on `node`, and for those that wait in
/// `partition`. Without `--all` it leaves out the partitions that are hidden or
/// closed to this user, although their jobs can run on the same node.
pub fn questions<'a>(node: &'a str, partition: &'a str) -> [[&'a str; 6]; 2] {
    let ask = |states, by, what| {
        let format = "--format=%A|%u|%T|%S|%r";
        ["--all", "--noheader", format, states, by, what]
    };
    [
        ask("--states=all", "--nodelist", node),
        ask("--states=PENDING", "--partition", partition),
    ]
}

/// The jobs in lines such as `12|somebody|PENDING|N/A|Resources` without the job
/// `this` of `user`.
///
/// # Errors
///
/// Returns a message with the line if a line of the input is missing one of the
/// five fields. An unknown state is not an error: it counts as running.
pub fn other_jobs(list: &str, this: &str, user: &str) -> Result<Vec<Job>, String> {
    const ENDED: [&str; 10] = [
        "BOOT_FAIL",
        "CANCELLED",
        "COMPLETED",
        "DEADLINE",
        "FAILED",
        "NODE_FAIL",
        "OUT_OF_MEMORY",
        "PREEMPTED",
        // Another cluster of a federation runs it. Only `--all` shows these.
        "REVOKED",
        "TIMEOUT",
    ];
    let mut jobs = Vec::new();
    for line in list.lines().map(str::trim).filter(|line| !line.is_empty()) {
        let parts: Vec<&str> = line.splitn(5, '|').collect();
        let [id, owner, state, start, reason] = parts[..] else {
            return Err(format!("no job: {line}"));
        };
        let job = Job {
            id: id.into(),
            own: owner == user,
            stage: match state {
                "PENDING" => Stage::Waits(reason.into()),
                // Whatever else there is counts as running.
                state if ENDED.contains(&state) => Stage::Ended,
                _ => Stage::Runs,
            },
            start: start.into(),
        };
        if id != this && !jobs.contains(&job) {
            jobs.push(job);
        }
    }
    Ok(jobs)
}

/// How long Slurm shows a job after its end.
///
/// # Errors
///
/// Returns a message if `scontrol` cannot be started or exits with a failure, or
/// if its output is invalid for [`memory`].
pub fn job_memory() -> Result<Duration, String> {
    memory(&output("scontrol", &["show", "config"])?)
}

/// Reads `MinJobAge` from the configuration of Slurm.
///
/// # Errors
///
/// Returns a message if the configuration is missing `PrivateData` or
/// `MinJobAge`, or if `MinJobAge` does not start with a whole number of seconds.
/// Also returns one if `PrivateData` lists `jobs`: Slurm then hides the jobs of
/// others, and none of them would be noticed.
pub fn memory(config: &str) -> Result<Duration, String> {
    let of = |name: &str| {
        let mut pairs = config.lines().filter_map(|line| line.split_once('='));
        let pair = pairs.find(|(key, _)| key.trim() == name);
        pair.map(|(_, value)| value.trim())
            .ok_or_else(|| format!("Slurm does not say its {name}"))
    };
    let private = of("PrivateData")?;
    if private.split(',').any(|what| what.trim() == "jobs") {
        return Err(format!("Slurm hides the jobs of others: {private}"));
    }
    let age = of("MinJobAge")?;
    let seconds = age
        .split_whitespace()
        .next()
        .and_then(|age| age.parse().ok());
    match seconds.ok_or_else(|| format!("no MinJobAge: {age}"))? {
        // It never forgets one.
        0 => Ok(Duration::MAX),
        seconds => Ok(Duration::from_secs(seconds)),
    }
}

/// The cores that this process may use, such as `3` or `0-7,16`.
///
/// # Errors
///
/// Returns a message if `/proc/self/status` cannot be read, or if this file is
/// missing the line `Cpus_allowed_list`.
pub fn cores() -> Result<String, String> {
    let status = read("/proc/self/status")?;
    let line = status
        .lines()
        .find_map(|line| line.strip_prefix("Cpus_allowed_list:"));
    Ok(line.ok_or("no list of cores")?.trim().to_owned())
}

/// Asks about the GPU that this process sees first.
///
/// # Errors
///
/// Returns a message if `nvidia-smi` cannot be started, or if it exits with a
/// failure, for example because the device is unavailable.
pub fn smi(query: &str) -> Result<String, String> {
    let visible = std::env::var("CUDA_VISIBLE_DEVICES").unwrap_or_default();
    let gpu = visible.split(',').next().filter(|gpu| !gpu.is_empty());
    let gpu = gpu.unwrap_or("0");
    output("nvidia-smi", &["-i", gpu, query, "--format=csv,noheader"])
}

/// Runs `program` and returns its trimmed standard output.
///
/// # Errors
///
/// Returns a message if `program` cannot be started, for example because its file
/// is missing, or if it does not exit successfully. The message has the exit
/// status, but not the standard error of the program.
pub fn output(program: &str, arguments: &[&str]) -> Result<String, String> {
    let mut command = Command::new(program);
    // Slurm prints times in the format of this variable.
    command.args(arguments).env("SLURM_TIME_FORMAT", "standard");
    let output = command.output();
    let output = output.map_err(|error| format!("{program}: {error}"))?;
    if !output.status.success() {
        return Err(format!("{program}: {}", output.status));
    }
    Ok(String::from_utf8_lossy(&output.stdout).trim().to_owned())
}

/// The processes of `list` without `own`.
///
/// # Errors
///
/// Returns a message with the first line of the input that is an invalid process
/// number, that is, neither empty nor a `u32`.
pub fn others(list: &str, own: u32) -> Result<Vec<u32>, String> {
    let pids = list.lines().map(str::trim).filter(|line| !line.is_empty());
    let pids = pids.map(|pid| pid.parse().map_err(|_| format!("no process: {pid}")));
    let mut pids = pids.collect::<Result<Vec<u32>, String>>()?;
    pids.retain(|pid| *pid != own);
    Ok(pids)
}

/// The 1-minute load from `/proc/loadavg`.
///
/// # Errors
///
/// Returns a message with `text` if it is missing a first word or that word is
/// no number.
pub fn load(text: &str) -> Result<f64, String> {
    let first = text.split_whitespace().next();
    first
        .and_then(|load| load.parse().ok())
        .ok_or_else(|| format!("no load: {text}"))
}

fn read(path: &str) -> Result<String, String> {
    fs::read_to_string(path).map_err(|error| format!("{path}: {error}"))
}

/// Some hosts do not have every setting.
fn setting(path: &str) -> String {
    read(path).map_or_else(|_| "unknown".into(), |text| text.trim().to_owned())
}
