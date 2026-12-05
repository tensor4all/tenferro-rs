use std::any::Any;
use std::fmt;
use std::sync::Arc;

use crate::runtime::{EventDomainError, EventDomainId, EventDomainOperation};

/// Opaque completion token produced by one event-domain run.
///
/// `wait` is repeatable and safe to call concurrently. A schedule may fan one
/// completion out to multiple foreign event domains, so implementations must
/// not consume the token on the first wait.
///
/// # Examples
///
/// ```
/// use tenferro_runtime::runtime::EventToken;
///
/// fn inspect(token: &dyn EventToken) -> tenferro_runtime::Result<()> {
///     let _origin = token.origin();
///     let _opaque = token.as_any();
///     token.wait()?;
///     token.wait()
/// }
/// ```
pub trait EventToken: fmt::Debug + Send + Sync + 'static {
    /// Return the token as [`Any`] for driver-specific inspection.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_runtime::{EventDomainDriver, EventDomainId};
    ///
    /// fn inspect(
    ///     driver: &dyn EventDomainDriver,
    ///     domain: EventDomainId,
    /// ) -> tenferro_runtime::Result<()> {
    ///     let mut run = driver.begin_run(domain)?;
    ///     let mut launch = || Ok(());
    ///     let token = run.enqueue(&[], &mut launch)?;
    ///     let _opaque = token.as_any();
    ///     Ok(())
    /// }
    /// ```
    fn as_any(&self) -> &dyn Any;

    /// Return the exact frozen event domain that produced this token.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_runtime::{EventDomainId, EventToken};
    ///
    /// fn inspect(token: &dyn EventToken, expected: EventDomainId) {
    ///     assert_eq!(token.origin(), expected);
    /// }
    /// ```
    fn origin(&self) -> EventDomainId;

    /// Wait on the host until this completion becomes ready.
    ///
    /// The runtime scheduler uses this repeatable host bridge only after it
    /// classifies a scheduled cross-domain transfer dependency. Destination
    /// drivers must not use it as a generic foreign-token fallback.
    ///
    /// # Errors
    ///
    /// Returns a typed backend or runtime error when the native completion
    /// reports failure.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_runtime::EventToken;
    ///
    /// fn wait_repeatably(token: &dyn EventToken) -> tenferro_runtime::Result<()> {
    ///     token.wait()?;
    ///     token.wait()
    /// }
    /// ```
    fn wait(&self) -> crate::Result<()>;
}

/// Per-execution state owned by one event domain.
///
/// # Examples
///
/// ```
/// use tenferro_runtime::{EventDomainId, EventDomainRun};
///
/// fn submit(
///     run: &mut dyn EventDomainRun,
///     domain: EventDomainId,
/// ) -> tenferro_runtime::Result<()> {
///     assert_eq!(run.domain(), domain);
///     let mut launch = || Ok(());
///     run.enqueue(&[], &mut launch)?;
///     run.drain()
/// }
/// ```
pub trait EventDomainRun: fmt::Debug + Send {
    /// Return the exact domain admitted by this run.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_runtime::{EventDomainId, EventDomainRun};
    ///
    /// fn inspect(run: &dyn EventDomainRun, expected: EventDomainId) {
    ///     assert_eq!(run.domain(), expected);
    /// }
    /// ```
    fn domain(&self) -> EventDomainId;

    /// Accept the single-domain coalesced submission fast path when supported.
    ///
    /// The scheduler calls this at most once per run, before any launch, and
    /// only after it has proven that every scheduled location and node of the
    /// run uses this exact domain and that the schedule contains no transfer
    /// node. Returning `true` promises that same-stream submission order alone
    /// orders this run's nodes: the scheduler then submits each launch through
    /// this run without dependency tokens and records no per-node completion,
    /// keeping only the run's own [`Self::drain`] retirement.
    ///
    /// Returning `false` (the default) keeps the per-node completion contract,
    /// so an unknown provider behaves exactly as before. A run must not return
    /// `true` unless it really keeps only submission order for ordering, because
    /// a node would otherwise be allowed to run before the node it depends on.
    /// Operation-level barriers that a launch needs for raw or vendor work are
    /// unaffected.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_runtime::EventDomainRun;
    ///
    /// fn keeps_per_node_completions(run: &mut dyn EventDomainRun) -> bool {
    ///     !run.enable_single_domain_coalescing()
    /// }
    /// ```
    fn enable_single_domain_coalescing(&mut self) -> bool {
        false
    }

    /// Enqueue one launch after its dependency tokens.
    ///
    /// # Errors
    ///
    /// Returns a typed runtime error when a dependency token is incompatible
    /// with this domain, native queue submission fails, or `launch` returns an
    /// error.
    ///
    /// The implementation must not invoke `launch` when dependency admission
    /// or waiting fails. After dependencies are admitted, it invokes `launch`
    /// exactly once without holding a driver lock. The closure submits work to
    /// the native queue; it does not wait for that work to complete.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_runtime::EventDomainRun;
    ///
    /// fn submit(run: &mut dyn EventDomainRun) -> tenferro_runtime::Result<()> {
    ///     let mut launched = false;
    ///     let mut launch = || {
    ///         launched = true;
    ///         Ok(())
    ///     };
    ///     run.enqueue(&[], &mut launch)?;
    ///     assert!(launched);
    ///     Ok(())
    /// }
    /// ```
    fn enqueue(
        &mut self,
        dependencies: &[Arc<dyn EventToken>],
        launch: &mut dyn FnMut() -> crate::Result<()>,
    ) -> crate::Result<Arc<dyn EventToken>>;

    /// Wait for all work already enqueued in this run.
    ///
    /// # Errors
    ///
    /// Returns the first driver-defined typed error, such as
    /// [`crate::Error::Internal`], when a queued completion reports failure or
    /// the native queue cannot be synchronized.
    ///
    /// Success and error are both retirement boundaries: before returning, the
    /// run must ensure that no previously enqueued work can access tensors,
    /// tokens, or native resources retained by the caller. An error reports the
    /// completion failure; it must not mean that work is still using those
    /// resources. Implementations must not unwind from this method.
    ///
    /// Draining observes already-progressing work. It must not require another
    /// event domain's drain call to start that work.
    ///
    /// Dropping a run must perform equivalent best-effort retirement when
    /// explicit draining is skipped by panic unwinding. Neither explicit
    /// draining nor implicit retirement may unwind into the caller.
    fn drain(&mut self) -> crate::Result<()>;
}

/// Runtime-owned factory for per-execution event-domain state.
///
/// # Examples
///
/// ```
/// use tenferro_runtime::{EventDomainDriver, EventDomainId};
///
/// fn begin(
///     driver: &dyn EventDomainDriver,
///     domain: EventDomainId,
/// ) -> tenferro_runtime::Result<()> {
///     let mut run = driver.begin_run(domain)?;
///     run.drain()
/// }
/// ```
pub trait EventDomainDriver: fmt::Debug + Send + Sync + 'static {
    /// Report whether this provider proves retirement before a scoped call returns.
    ///
    /// The default is conservative: asynchronous queues and providers with
    /// unknown retirement semantics cannot admit borrowed scoped inputs.
    fn supports_scoped_read_only(&self) -> bool {
        false
    }

    /// Begin one isolated execution run for exactly `domain`.
    ///
    /// # Errors
    ///
    /// Returns a driver-defined typed error, such as [`crate::Error::Internal`],
    /// when native queue, stream, or per-run event-state allocation fails, or
    /// when the domain cannot admit a new run.
    fn begin_run(&self, domain: EventDomainId) -> crate::Result<Box<dyn EventDomainRun>>;
}

/// Completion token returned by the blocking immediate domain.
#[derive(Debug)]
struct ReadyEventToken {
    origin: EventDomainId,
}

impl EventToken for ReadyEventToken {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn origin(&self) -> EventDomainId {
        self.origin
    }

    fn wait(&self) -> crate::Result<()> {
        Ok(())
    }
}

/// Blocking event-domain driver used by synchronous CPU engines.
///
/// # Examples
///
/// ```
/// use tenferro_runtime::runtime::ImmediateEventDomainDriver;
///
/// let _driver = ImmediateEventDomainDriver::new();
/// ```
///
/// The driver keeps the ready token of the one domain it has served, so the
/// coalesced runs it opens share it instead of each allocating its own.
#[derive(Clone, Debug, Default)]
pub struct ImmediateEventDomainDriver {
    ready: std::sync::OnceLock<(EventDomainId, Arc<dyn EventToken>)>,
}

impl ImmediateEventDomainDriver {
    /// Construct a blocking immediate driver.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_runtime::runtime::ImmediateEventDomainDriver;
    ///
    /// let _driver = ImmediateEventDomainDriver::new();
    /// ```
    #[must_use]
    pub const fn new() -> Self {
        Self {
            ready: std::sync::OnceLock::new(),
        }
    }
}

impl EventDomainDriver for ImmediateEventDomainDriver {
    fn supports_scoped_read_only(&self) -> bool {
        true
    }

    fn begin_run(&self, domain: EventDomainId) -> crate::Result<Box<dyn EventDomainRun>> {
        let (ready_domain, ready) = self.ready.get_or_init(|| {
            (
                domain,
                Arc::new(ReadyEventToken { origin: domain }) as Arc<dyn EventToken>,
            )
        });
        // A different domain on the same driver is served lazily by the run.
        let shared_token = (*ready_domain == domain).then(|| Arc::clone(ready));
        Ok(Box::new(ImmediateEventDomainRun {
            domain,
            coalesced: false,
            shared_token,
        }))
    }
}

#[derive(Debug)]
struct ImmediateEventDomainRun {
    domain: EventDomainId,
    /// Set when the scheduler proved that this run is the only domain and has
    /// no transfer node. Every launch retires before `enqueue` returns here, so
    /// submission order alone already orders the run's nodes and the per-node
    /// completion tokens carry no information.
    coalesced: bool,
    /// The token every coalesced completion reports: the driver's, or one
    /// created on first use when the driver serves another domain.
    ///
    /// A coalesced run's token only carries the domain, so one shared token
    /// answers every node instead of one allocation per node.
    shared_token: Option<Arc<dyn EventToken>>,
}

impl EventDomainRun for ImmediateEventDomainRun {
    fn domain(&self) -> EventDomainId {
        self.domain
    }

    fn enable_single_domain_coalescing(&mut self) -> bool {
        self.coalesced = true;
        true
    }

    fn enqueue(
        &mut self,
        dependencies: &[Arc<dyn EventToken>],
        launch: &mut dyn FnMut() -> crate::Result<()>,
    ) -> crate::Result<Arc<dyn EventToken>> {
        for dependency in dependencies {
            let actual = dependency.origin();
            if actual != self.domain {
                return Err(crate::Error::from(
                    EventDomainError::DependencyDomainMismatch {
                        operation: EventDomainOperation::Enqueue,
                        node_index: None,
                        expected: self.domain,
                        actual,
                    },
                ));
            }
            dependency.wait()?;
        }
        launch()?;
        if self.coalesced {
            let token = self.shared_token.get_or_insert_with(|| {
                Arc::new(ReadyEventToken {
                    origin: self.domain,
                }) as Arc<dyn EventToken>
            });
            return Ok(Arc::clone(token));
        }
        Ok(Arc::new(ReadyEventToken {
            origin: self.domain,
        }))
    }

    fn drain(&mut self) -> crate::Result<()> {
        Ok(())
    }
}

#[cfg(test)]
mod tests;
