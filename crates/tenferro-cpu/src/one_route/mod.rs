//! CPU resources for the validated execution route.
//!
//! An engine runs on the calling thread ([`serial`]) or on a pool that the
//! caller built ([`engine`]). tenferro creates no threads.
//! [`CpuEngineExt::with_lanes`] splits an engine for concurrent calls:
//!
//! ```
//! use tenferro_core::{engine::Engine, op::{apply, Error, Op}, tensor::Tensor};
//! use tenferro_cpu::one_route::{engine, CpuEngineExt};
//!
//! # #[derive(Debug)]
//! # struct Double;
//! # impl Op for Double {
//! #     fn infer(&self, _: &mut tenferro_core::op::Shapes, x: &[tenferro_core::op::Meta],
//! #              y: &mut tenferro_core::op::Metas) -> Result<(), Error> {
//! #         y.push(x[0].clone());
//! #         Ok(())
//! #     }
//! #     fn run(&self, call: tenferro_core::op::Call<'_>) -> Result<(), Error> {
//! #         let (_, x, y) = call.open(self)?;
//! #         y[0].load(x[0], |v: &mut [f64]| { v.iter_mut().for_each(|v| *v *= 2.0); Ok(()) })
//! #     }
//! # }
//! let pool = threadteam::Pool::builder().threads(2).build()?;
//! let mut engine = engine(pool);
//! let x = [Tensor::new([1], &[1.0])?, Tensor::new([1], &[2.0])?];
//! let one_each = vec![1; engine.threads().min(2)];
//! let y = engine.with_lanes(&one_each, |i, lane| apply(&Double, lane, [&x[i]]))?;
//! for (i, y) in y.into_iter().enumerate() {
//!     assert_eq!(y?.map()?.host::<f64>()?.data(), &[2.0 * (i + 1) as f64]);
//! }
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

mod token;

use std::rc::Rc;

use tenferro_core::{
    engine::{Device, Engine, Execution, Lane, Workspace},
    op::Error,
};
use threadteam::{Exec, Team};

use crate::contraction::{emit_team_reservation_warning, ExecutionResources};
use token::LaneToken;

/// The threads of a CPU engine.
///
/// It has no public constructor; [`serial`] and [`engine`] make the engine
/// around it.
///
/// # Examples
///
/// ```
/// use tenferro_cpu::one_route::Cpu;
/// fn is_parallel(cpu: &Cpu) -> bool { cpu.threads() > 1 }
/// ```
pub struct Cpu(Threads);

enum Threads {
    /// The calling thread.
    Serial,
    /// The caller's pool, whose workers are reserved for this engine.
    Team(Box<Team>),
    /// The share of a lane in the threads of the engine that was split.
    Lane(Rc<LaneToken>),
}

impl Device for Cpu {
    fn host_combine(
        &mut self,
        x: tenferro_core::tensor::View<'_>,
        conj: bool,
        y: &mut tenferro_core::target::Target<'_>,
        mode: tenferro_core::target::TargetMode,
    ) -> Result<(), Error> {
        self.with_token(|exec| Cpu::combine_host(x, conj, y, mode, exec))
    }

    fn with_host_exec(&mut self, f: &mut dyn FnMut(Exec<'_>)) -> Result<(), Error> {
        self.with_token(|exec| {
            f(exec);
            Ok(())
        })
    }
}

impl std::fmt::Debug for Cpu {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Cpu")
            .field("threads", &self.threads())
            .field("lane", &matches!(self.0, Threads::Lane(_)))
            .finish()
    }
}

impl Cpu {
    /// How many threads one call may use, with the calling one.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_cpu::one_route::Cpu;
    /// fn chunks(cpu: &Cpu, len: usize) -> usize { cpu.threads().min(len) }
    /// ```
    pub fn threads(&self) -> usize {
        match &self.0 {
            Threads::Serial => 1,
            Threads::Team(team) => team.size().get(),
            Threads::Lane(token) => token.threads(),
        }
    }

    /// Lends the token for all threads of this engine. It is the only way to
    /// them, and it is a callback because the token of a lane ends with the
    /// lane.
    ///
    /// The token has 200 bytes, and to copy one that was just written takes
    /// longer than the rest of the call. So the common engine makes it as the
    /// argument of `f`, apart from the others, and `f` is compiled into its
    /// caller.
    #[inline]
    fn with_token<R>(&mut self, f: impl FnOnce(Exec<'_>) -> Result<R, Error>) -> Result<R, Error> {
        if let Threads::Serial = self.0 {
            return f(Exec::serial());
        }
        self.with_shared_token(f)
    }

    /// [`with_token`](Self::with_token) for the threads of a pool.
    #[inline(never)]
    fn with_shared_token<R>(
        &mut self,
        f: impl FnOnce(Exec<'_>) -> Result<R, Error>,
    ) -> Result<R, Error> {
        match &mut self.0 {
            Threads::Serial => f(Exec::serial()),
            Threads::Team(team) => {
                let width = team.size().get();
                f(team.exec_mut(width))
            }
            Threads::Lane(token) => token.lend(f),
        }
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
    /// fn threads(e: &Execution<'_>) -> usize { e.cpu().map_or(0, |cpu| cpu.threads()) }
    /// ```
    fn cpu(&self) -> Option<&Cpu>;

    /// Calls a kernel with the token for the threads of the engine and with its
    /// scratch. The token takes the place of a pool: `threadteam` starts the
    /// tasks, and a kernel splits the token instead of starting any.
    ///
    /// # Errors
    /// Returns [`Error::Unsupported`] unless this is a CPU execution,
    /// [`Error::Lanes`] on an engine that was kept after its lane ended, and
    /// the error of `kernel`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::{engine::Execution, op::Error};
    /// use tenferro_cpu::one_route::CpuExt;
    /// fn ones(e: &mut Execution<'_>, len: usize) -> Result<f64, Error> {
    ///     e.with_exec(|exec, mut work| {
    ///         let tasks = exec.budget().get();
    ///         let mut chunks: Vec<_> = work.scratch(len, 0.0)?.chunks_mut(len.div_ceil(tasks).max(1)).collect();
    ///         let shares = vec![1; chunks.len()];
    ///         exec.fork_sized_slots(&shares, &mut chunks, |_, chunk, _| chunk.fill(1.0))
    ///             .map_err(|error| Error::Lanes(error.to_string()))?;
    ///         Ok(chunks.iter().flat_map(|chunk| chunk.iter()).sum())
    ///     })
    /// }
    /// ```
    ///
    /// The token stays in the kernel:
    ///
    /// ```compile_fail
    /// use tenferro_core::{engine::Execution, op::Error};
    /// use tenferro_cpu::one_route::CpuExt;
    /// fn keep(e: &mut Execution<'_>) -> Result<threadteam::Exec<'static>, Error> {
    ///     e.with_exec(|exec, _| Ok(exec))
    /// }
    /// ```
    fn with_exec<R>(
        &mut self,
        kernel: impl FnOnce(Exec<'_>, Workspace<'_>) -> Result<R, Error>,
    ) -> Result<R, Error>;
}

impl CpuExt for Execution<'_> {
    #[inline]
    fn cpu(&self) -> Option<&Cpu> {
        self.device()
    }

    #[inline(always)]
    fn with_exec<R>(
        &mut self,
        kernel: impl FnOnce(Exec<'_>, Workspace<'_>) -> Result<R, Error>,
    ) -> Result<R, Error> {
        // Not `ok_or`: it would make an error, and drop it, in every call.
        let Some((cpu, workspace)) = self.device_and_workspace::<Cpu>() else {
            return Err(Error::Unsupported);
        };
        if let Threads::Serial = cpu.0 {
            return kernel(Exec::serial(), workspace);
        }
        cpu.with_shared_token(|exec| kernel(exec, workspace))
    }
}

/// What a CPU engine offers besides running ops.
///
/// # Examples
///
/// ```
/// use tenferro_cpu::one_route::{serial, CpuEngineExt};
/// assert_eq!(serial().threads(), 1);
/// ```
pub trait CpuEngineExt {
    /// How many threads one call may use, with the calling one; zero if this
    /// is not a CPU engine. It is one after [`engine`] could not reserve the
    /// workers of the pool.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_cpu::one_route::{engine, CpuEngineExt};
    /// let pool = threadteam::Pool::builder().threads(1).build()?;
    /// assert_eq!(engine(pool).threads(), 1);
    /// # Ok::<(), threadteam::Error>(())
    /// ```
    fn threads(&self) -> usize;

    /// Splits this engine into lanes that run at the same time (E4), and
    /// returns their results in order.
    ///
    /// Lane `i` is an engine with `shares[i]` threads of this one, and `f(i,
    /// lane)` runs on the first of them. The lanes run on the threads of this
    /// engine: none is created, and the shares never exceed what it has.
    /// Threads that no share names stay idle. A lane can be split again.
    ///
    /// **Resources.** A lane has scratch of its own, which this engine keeps
    /// for the next split, so repeated splits allocate no scratch. The host
    /// pool and the plan cache are those of this engine, and so are their
    /// bounds. Results may be tensors; they outlive the lane like any other.
    ///
    /// **Failure (E5).** An error of an op is a result of `f` and breaks
    /// nothing. A panic in a lane breaks that lane, all lanes finish, and then
    /// this engine is broken too, unless the lane recovered.
    ///
    /// # Errors
    /// Checked in this order: returns [`Error::EngineBroken`] on a broken
    /// engine, [`Error::Unsupported`] unless this is a CPU engine, and
    /// [`Error::Lanes`] on an engine that was kept after its lane ended, or if
    /// a share is zero or the shares exceed the threads. In these cases no lane
    /// is made, `f` does not run, and the state of the engine does not change.
    ///
    /// After a panic in a lane the error is [`Error::EngineBroken`] with the
    /// cause of the first such lane, and the results of the others are dropped.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::op::Error;
    /// use tenferro_cpu::one_route::{serial, CpuEngineExt};
    /// let mut engine = serial();
    /// assert_eq!(engine.with_lanes(&[1], |i, lane| (i, lane.threads()))?, [(0, 1)]);
    /// assert!(matches!(engine.with_lanes(&[1, 1], |_, _| ()), Err(Error::Lanes(_))));
    /// # Ok::<(), Error>(())
    /// ```
    ///
    /// The engine is borrowed until all lanes have ended:
    ///
    /// ```compile_fail,E0502
    /// use tenferro_cpu::one_route::{serial, CpuEngineExt};
    /// let mut engine = serial();
    /// let _ = engine.with_lanes(&[1], |_, _| engine.usage());
    /// ```
    ///
    /// A lane is not a result of the closure, neither as a borrow nor as an
    /// engine, because a result is `Send`:
    ///
    /// ```compile_fail
    /// use tenferro_cpu::one_route::{serial, CpuEngineExt};
    /// let _ = serial().with_lanes(&[1], |_, lane| lane);
    /// ```
    ///
    /// ```compile_fail,E0277
    /// use tenferro_cpu::one_route::{serial, CpuEngineExt};
    /// let _ = serial().with_lanes(&[1], |_, lane| std::mem::replace(lane, serial()));
    /// ```
    ///
    /// Safe code can still take the engine out of its lane and keep it on the
    /// thread of the lane, for example in a thread-local. Once the lane has
    /// ended, such an engine has no access to the threads any more:
    /// [`CpuExt::with_exec`] and `with_lanes` return [`Error::Lanes`]. Only the
    /// threads are revoked. The engine owns its scratch and goes on using it,
    /// and an op that needs no token still runs.
    fn with_lanes<R: Send>(
        &mut self,
        shares: &[usize],
        f: impl Fn(usize, &mut Engine) -> R + Sync,
    ) -> Result<Vec<R>, Error>;
}

impl CpuEngineExt for Engine {
    fn threads(&self) -> usize {
        self.host_device::<Cpu>().map_or(0, Cpu::threads)
    }

    fn with_lanes<R: Send>(
        &mut self,
        shares: &[usize],
        f: impl Fn(usize, &mut Engine) -> R + Sync,
    ) -> Result<Vec<R>, Error> {
        // `split` makes its lanes before it calls back, so the shares are checked
        // first. A split into no lanes makes nothing, and refuses a broken or a
        // foreign engine before the shares count.
        let threads = self.split(0, |cpu: &mut Cpu, _| {
            cpu.with_token(|exec| Ok(exec.budget().get()))
        })?;
        let total = shares
            .iter()
            .try_fold(0_usize, |sum, &share| sum.checked_add(share));
        if shares.contains(&0) || total.is_none_or(|total| total > threads) {
            // Not the shares themselves: there may be any number of them.
            return Err(Error::Lanes(format!(
                "each of the {} shares must be at least one, and together they \
                 may not exceed the {threads} threads of the engine",
                shares.len()
            )));
        }
        self.split(shares.len(), |cpu: &mut Cpu, lanes| {
            let mut slots: Vec<(&mut Lane, Option<R>)> =
                lanes.iter_mut().map(|lane| (lane, None)).collect();
            cpu.with_token(|exec| {
                exec.fork_sized_slots(shares, &mut slots, |index, (lane, result), child| {
                    *result = LaneToken::scope(child, |token| {
                        lane.run(Cpu(Threads::Lane(token)), |engine| f(index, engine))
                    })
                    .ok();
                })
                .map_err(|error| Error::Lanes(error.to_string()))
            })?;
            // Only a lane that panicked has no result, and `split` reports it.
            Ok(slots.into_iter().filter_map(|(_, result)| result).collect())
        })
    }
}

/// Constructs a CPU engine that runs on the calling thread.
///
/// # Examples
///
/// ```
/// let _ = tenferro_cpu::one_route::serial();
/// ```
pub fn serial() -> Engine {
    Engine::new(Cpu(Threads::Serial))
}

/// Constructs a CPU engine on the caller's pool, which it takes over.
///
/// The engine reserves all workers of the pool as long as it lives. If it
/// cannot do that within ten seconds, because they are busy, it prints a
/// warning and runs on the calling thread; [`CpuEngineExt::threads`] then
/// returns one. A pool of one thread is dropped, because the calling thread
/// does the same.
///
/// The FFT runs on the calling thread.
///
/// # Examples
///
/// ```
/// use tenferro_cpu::one_route::{engine, CpuEngineExt};
/// let pool = threadteam::Pool::builder().threads(2).build()?;
/// assert!((1..=2).contains(&engine(pool).threads()));
/// # Ok::<(), threadteam::Error>(())
/// ```
pub fn engine(pool: threadteam::Pool) -> Engine {
    if pool.width().get() == 1 {
        return serial();
    }
    match ExecutionResources::reserve_team(pool) {
        Ok(team) => Engine::new(Cpu(Threads::Team(Box::new(team)))),
        Err(error) => {
            emit_team_reservation_warning(&format!(
                "tenferro-cpu: one_route::engine {error}; running on the calling thread"
            ));
            serial()
        }
    }
}

#[cfg(test)]
mod tests;
