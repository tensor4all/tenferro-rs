//! What the machine does around a block. All of it is read off the clock, and
//! no setting is changed.

use std::{fs, process::Command};

/// Largest 1-minute load around a block.
pub const LOAD: f64 = 2.0;

/// A job of Slurm.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Job {
    pub id: String,
    pub user: String,
    /// Why it does not run yet, or `None` for a job that runs.
    pub waits_for: Option<String>,
}

/// What `nvidia-smi`, Slurm and the kernel said at one moment.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct State {
    /// Clocks, reasons for throttling, power and temperature, as printed.
    pub gpu: String,
    /// Processes on the GPU besides this one.
    pub others: Vec<u32>,
    /// Jobs of other users: those on this node, and those that wait in the
    /// partition of this job.
    pub jobs: Vec<Job>,
    pub load: f64,
    pub governor: String,
    pub boost: String,
}

impl State {
    pub fn read() -> Result<Self, String> {
        let query = "clocks.sm,clocks.mem,clocks_throttle_reasons.active,pstate,\
                     power.draw,temperature.gpu,utilization.gpu";
        let core = cores()?;
        let core = core.split(['-', ',']).next().unwrap_or("0").to_owned();
        let cpu = "/sys/devices/system/cpu";
        let governor = format!("{cpu}/cpu{core}/cpufreq/scaling_governor");
        Ok(Self {
            gpu: smi(&format!("--query-gpu={query}"))?,
            others: others(&smi("--query-compute-apps=pid")?, std::process::id())?,
            jobs: jobs()?,
            load: load(&read("/proc/loadavg")?)?,
            governor: setting(&governor),
            boost: setting(&format!("{cpu}/cpufreq/boost")),
        })
    }

    /// Why no block may start now, and why one that ends now does not count.
    pub fn violation(&self) -> Option<String> {
        let mut running = self.jobs.iter().filter(|job| job.waits_for.is_none());
        if !self.others.is_empty() {
            Some(format!("other processes on the GPU: {:?}", self.others))
        } else if self.load > LOAD {
            Some(format!("the load is {}, more than {LOAD}", self.load))
        } else {
            running
                .next()
                .map(|job| format!("another user runs {job:?}"))
        }
    }

    /// A job of another user that waits for what this one holds. Waiting would
    /// not help it, so this one has to end.
    pub fn needed_by(&self) -> Option<&Job> {
        self.jobs.iter().find(|job| {
            let reason = job.waits_for.as_deref();
            reason.is_some_and(|reason| ["Resources", "Priority"].contains(&reason))
        })
    }
}

/// Whether a list of cores, such as `3` or `0-7,16`, is a single one.
pub fn is_pinned(cores: &str) -> bool {
    !cores.is_empty() && !cores.contains(['-', ','])
}

/// Asks Slurm for the jobs of other users. Fails outside of a job.
fn jobs() -> Result<Vec<Job>, String> {
    let of = |name: &str| std::env::var(name).map_err(|_| format!("no Slurm job: {name} is unset"));
    let (own, node) = (of("SLURM_JOB_USER")?, of("SLURMD_NODENAME")?);
    let partition = of("SLURM_JOB_PARTITION")?;
    let ask = |which: &[&str]| {
        let format = ["--noheader", "--format=%i|%u|%T|%r"];
        output("squeue", &[&format, which].concat())
    };
    let here = ask(&["--nodelist", &node])?;
    let waiting = ask(&["--states=PENDING", "--partition", &partition])?;
    jobs_of_others(&format!("{here}\n{waiting}"), &own)
}

/// The jobs in lines such as `12|somebody|PENDING|Resources` without those of
/// `own`.
pub fn jobs_of_others(list: &str, own: &str) -> Result<Vec<Job>, String> {
    let mut jobs = Vec::new();
    for line in list.lines().map(str::trim).filter(|line| !line.is_empty()) {
        let parts: Vec<&str> = line.splitn(4, '|').collect();
        let [id, user, state, reason] = parts[..] else {
            return Err(format!("no job: {line}"));
        };
        let job = Job {
            id: id.into(),
            user: user.into(),
            waits_for: (state == "PENDING").then(|| reason.into()),
        };
        if user != own && !jobs.contains(&job) {
            jobs.push(job);
        }
    }
    Ok(jobs)
}

/// The cores that this process may use, such as `3` or `0-7,16`.
pub fn cores() -> Result<String, String> {
    let status = read("/proc/self/status")?;
    let line = status
        .lines()
        .find_map(|line| line.strip_prefix("Cpus_allowed_list:"));
    Ok(line.ok_or("no list of cores")?.trim().to_owned())
}

/// Asks about the GPU that this process sees first.
pub fn smi(query: &str) -> Result<String, String> {
    let visible = std::env::var("CUDA_VISIBLE_DEVICES").unwrap_or_default();
    let gpu = visible.split(',').next().filter(|gpu| !gpu.is_empty());
    let gpu = gpu.unwrap_or("0");
    output("nvidia-smi", &["-i", gpu, query, "--format=csv,noheader"])
}

pub fn output(program: &str, arguments: &[&str]) -> Result<String, String> {
    let output = Command::new(program).args(arguments).output();
    let output = output.map_err(|error| format!("{program}: {error}"))?;
    if !output.status.success() {
        return Err(format!("{program}: {}", output.status));
    }
    Ok(String::from_utf8_lossy(&output.stdout).trim().to_owned())
}

/// The processes of `list` without `own`.
pub fn others(list: &str, own: u32) -> Result<Vec<u32>, String> {
    let pids = list.lines().map(str::trim).filter(|line| !line.is_empty());
    let pids = pids.map(|pid| pid.parse().map_err(|_| format!("no process: {pid}")));
    let mut pids = pids.collect::<Result<Vec<u32>, String>>()?;
    pids.retain(|pid| *pid != own);
    Ok(pids)
}

/// The 1-minute load from `/proc/loadavg`.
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
