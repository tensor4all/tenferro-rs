//! What the machine does around a block. All of it is read off the clock, and
//! nothing is changed.

use std::{fs, process::Command};

/// Largest 1-minute load before the start.
pub const LOAD: f64 = 2.0;

/// What `nvidia-smi` and the kernel said at one moment.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct State {
    /// Clocks, reasons for throttling, power and temperature, as printed.
    pub gpu: String,
    /// Processes on the GPU besides this one.
    pub others: Vec<u32>,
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
            load: load(&read("/proc/loadavg")?)?,
            governor: setting(&governor),
            boost: setting(&format!("{cpu}/cpufreq/boost")),
        })
    }

    /// Why a block between two such states does not count.
    pub fn violation(&self) -> Option<String> {
        (!self.others.is_empty()).then(|| format!("other processes on the GPU: {:?}", self.others))
    }

    /// Why no block may start, on a host whose `cores` this process may use.
    pub fn refusal(&self, cores: &str) -> Option<String> {
        if self.load > LOAD {
            Some(format!("the load is {}, more than {LOAD}", self.load))
        } else if cores.contains(['-', ',']) {
            Some(format!("this process is not pinned to one core: {cores}"))
        } else {
            self.violation()
        }
    }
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
