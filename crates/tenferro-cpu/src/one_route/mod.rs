//! CPU resources for the validated execution route.

use tenferro_core::engine::{Device, Engine, Execution};

/// CPU resources, optionally holding a caller-supplied pool.
///
/// ```
/// let _ = tenferro_cpu::one_route::serial();
/// ```
pub struct Cpu(Option<threadteam::Pool>);
impl Device for Cpu {}

/// Checked CPU access for a validated execution borrow.
///
/// ```
/// use tenferro_core::engine::Execution;
/// use tenferro_cpu::one_route::CpuExt;
/// fn is_cpu(e: &Execution<'_>) -> bool { e.cpu().is_some() }
/// ```
pub trait CpuExt {
    /// Returns the CPU resources when this is a CPU execution.
    fn cpu(&self) -> Option<&Cpu>;
}

impl CpuExt for Execution<'_> {
    fn cpu(&self) -> Option<&Cpu> {
        self.device()
    }
}

impl Cpu {
    /// Borrows the caller's pool, if supplied.
    ///
    /// ```
    /// fn is_serial(cpu: &tenferro_cpu::one_route::Cpu) -> bool { cpu.pool().is_none() }
    /// ```
    pub fn pool(&self) -> Option<&threadteam::Pool> {
        self.0.as_ref()
    }
}

/// Constructs a calling-thread CPU engine with no pool.
///
/// ```
/// let _ = tenferro_cpu::one_route::serial();
/// ```
pub fn serial() -> Engine {
    Engine::new(Cpu(None))
}

/// Constructs a CPU engine owning the caller's pool. FFT runs on the calling thread.
///
/// ```
/// let pool = threadteam::Pool::builder().threads(1).build().unwrap();
/// let _ = tenferro_cpu::one_route::engine(pool);
/// ```
pub fn engine(pool: threadteam::Pool) -> Engine {
    Engine::new(Cpu(Some(pool)))
}
