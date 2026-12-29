//! CPU resources for the validated execution route.

use tenferro_core::engine::{Device, Engine, Execution};

/// CPU resources, optionally holding a caller-supplied pool.
///
/// # Examples
///
/// ```
/// let _ = tenferro_cpu::one_route::serial();
/// ```
pub struct Cpu(Option<threadteam::Pool>);
impl Device for Cpu {}

impl std::fmt::Debug for Cpu {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Cpu")
            .field("pool", &self.0.is_some())
            .finish()
    }
}

/// Checked CPU access for a validated execution borrow.
///
/// # Examples
///
/// ```
/// use tenferro_core::engine::Execution;
/// use tenferro_cpu::one_route::CpuExt;
/// fn is_cpu(e: &Execution<'_>) -> bool { e.cpu().is_some() }
/// ```
pub trait CpuExt {
    /// Returns the CPU resources when this is a CPU execution.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::engine::Execution;
    /// use tenferro_cpu::one_route::CpuExt;
    /// fn has_pool(e: &Execution<'_>) -> bool { e.cpu().is_some_and(|cpu| cpu.pool().is_some()) }
    /// ```
    fn cpu(&self) -> Option<&Cpu>;
}

impl CpuExt for Execution<'_> {
    #[inline]
    fn cpu(&self) -> Option<&Cpu> {
        self.device()
    }
}

impl Cpu {
    /// Borrows the caller's pool, if supplied.
    ///
    /// # Examples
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
/// # Examples
///
/// ```
/// let _ = tenferro_cpu::one_route::serial();
/// ```
pub fn serial() -> Engine {
    Engine::new(Cpu(None))
}

/// Constructs a CPU engine owning the caller's pool. FFT runs on the calling thread.
///
/// # Examples
///
/// ```
/// let pool = threadteam::Pool::builder().threads(1).build().unwrap();
/// let _ = tenferro_cpu::one_route::engine(pool);
/// ```
pub fn engine(pool: threadteam::Pool) -> Engine {
    Engine::new(Cpu(Some(pool)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use tenferro_core::{
        op::{apply, Call, Dims, Error, Meta, Metas, Op, Shapes, NO_INPUTS},
        tensor::DType,
    };

    #[derive(Debug)]
    struct Probe;

    impl Op for Probe {
        fn infer(&self, _: &mut Shapes, _: &[Meta], outputs: &mut Metas) -> Result<(), Error> {
            outputs.push(Meta::new(DType::F64, Dims::new(&[1])));
            Ok(())
        }

        fn run(&self, call: Call<'_>) -> Result<(), Error> {
            let (execution, _, targets) = call.open(self)?;
            let cpu = execution.cpu().ok_or(Error::Unsupported)?;
            let _ = cpu.pool();
            targets[0].acquire_fresh::<f64>()?.fill(1.0)
        }
    }

    #[test]
    fn cpu_resources_and_pool_accessors() {
        let mut serial_engine = serial();
        apply(&Probe, &mut serial_engine, NO_INPUTS).unwrap();
        let pool = threadteam::Pool::builder().threads(1).build().unwrap();
        let mut pooled = engine(pool);
        apply(&Probe, &mut pooled, NO_INPUTS).unwrap();
    }
}
