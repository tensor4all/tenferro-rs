//! Event-domain identity vocabulary shared by the runtime and the error type.
//!
//! These types sit below `error` because `Error::EventDomain` carries
//! [`EventDomainError`] by value. The module depends on nothing else in the
//! crate; `runtime` re-exports every item so the public paths do not change.

use std::fmt;
use std::num::NonZeroU64;

#[cfg(test)]
mod tests;

/// Opaque identity allocated for one [`Runtime`](crate::Runtime) instance.
///
/// The runtime uses this value to namespace snapshots, event domains, and
/// prepared execution. Construction and numeric access remain crate-private so
/// callers can compare identities without manufacturing one.
///
/// # Examples
///
/// ```
/// use std::fmt::Debug;
/// use tenferro_runtime::RuntimeId;
///
/// fn requires_debug<T: Debug>() {}
/// requires_debug::<RuntimeId>();
/// ```
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct RuntimeId(NonZeroU64);

impl RuntimeId {
    // INVARIANT: Runtime construction is the sole production allocator; the
    // crate-private constructor keeps the numeric representation opaque.
    #[allow(dead_code)]
    pub(crate) const fn from_nonzero(value: NonZeroU64) -> Self {
        Self(value)
    }

    // INVARIANT: Runtime internals read the value only to namespace runtime
    // snapshots, event domains, and prepared-work validation.
    #[allow(dead_code)]
    pub(crate) const fn get(self) -> NonZeroU64 {
        self.0
    }
}

/// Opaque monotonically increasing configuration epoch for one runtime.
///
/// A new epoch is published when a runtime reconfiguration changes its
/// execution snapshot; prepared work from an older epoch is rejected.
///
/// # Examples
///
/// ```
/// use std::fmt::Debug;
/// use tenferro_runtime::RuntimeEpoch;
///
/// fn requires_debug<T: Debug>() {}
/// requires_debug::<RuntimeEpoch>();
/// ```
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct RuntimeEpoch(NonZeroU64);

impl RuntimeEpoch {
    // INVARIANT: A newly built runtime starts at epoch one; publication is the
    // only production path that advances it.
    #[allow(dead_code)]
    pub(crate) const fn one() -> Self {
        Self(NonZeroU64::MIN)
    }

    // INVARIANT: Snapshot construction supplies validated nonzero epochs while
    // keeping the representation private to the runtime crate.
    #[allow(dead_code)]
    pub(crate) const fn from_nonzero(value: NonZeroU64) -> Self {
        Self(value)
    }

    // INVARIANT: Runtime snapshot and prepared-work validation are the only
    // production consumers of the numeric epoch.
    #[allow(dead_code)]
    pub(crate) const fn get(self) -> NonZeroU64 {
        self.0
    }

    // INVARIANT: Reconfiguration uses `None` to report epoch exhaustion before
    // publishing a wrapped value.
    #[allow(dead_code)]
    pub(crate) fn checked_next(self) -> Option<Self> {
        self.0
            .get()
            .checked_add(1)
            .and_then(NonZeroU64::new)
            .map(Self)
    }
}

/// Opaque runtime-local identity assigned to one frozen engine registration.
///
/// The identity is part of the durable registration contract: it is preserved
/// when the same registration is carried into a later snapshot, changes when
/// that registration is replaced, and participates in event-domain identity.
/// Its equality, ordering, and hashing include the private issuer and ordinal;
/// debug output exposes only the useful ordinal.
///
/// # Examples
///
/// ```
/// use std::fmt::Debug;
/// use tenferro_runtime::RegistrationIdentity;
///
/// fn requires_debug<T: Debug>() {}
/// requires_debug::<RegistrationIdentity>();
/// ```
#[derive(Clone, Copy, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct RegistrationIdentity {
    issuer: NonZeroU64,
    ordinal: NonZeroU64,
}

impl RegistrationIdentity {
    // INVARIANT: The runtime registration allocator is the sole production
    // issuer; callers receive and compare the opaque identity only.
    #[allow(dead_code)]
    pub(crate) const fn new(issuer: NonZeroU64, ordinal: NonZeroU64) -> Self {
        Self { issuer, ordinal }
    }

    /// Return this registration's runtime-local ordinal.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::fmt::Debug;
    /// use tenferro_runtime::RegistrationIdentity;
    ///
    /// fn requires_debug<T: Debug>() {}
    /// requires_debug::<RegistrationIdentity>();
    /// ```
    pub fn ordinal(self) -> NonZeroU64 {
        self.ordinal
    }
}

impl fmt::Debug for RegistrationIdentity {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("RegistrationIdentity")
            .field("ordinal", &self.ordinal)
            .finish()
    }
}

/// Provenance-qualified identity of one frozen direct-engine event domain.
///
/// An event domain is identified by the runtime that owns it, the immutable
/// configuration epoch that published it, and the frozen registration identity
/// of the direct engine slot. It is not a reusable slot number.
///
/// # Examples
///
/// ```
/// use tenferro_runtime::EventDomainId;
///
/// fn inspect(domain: EventDomainId) {
///     let _runtime = domain.runtime_id();
///     let _epoch = domain.epoch();
///     let _registration = domain.registration_identity();
/// }
/// ```
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct EventDomainId {
    runtime_id: RuntimeId,
    epoch: RuntimeEpoch,
    registration_identity: RegistrationIdentity,
}

impl EventDomainId {
    pub(crate) const fn new(
        runtime_id: RuntimeId,
        epoch: RuntimeEpoch,
        registration_identity: RegistrationIdentity,
    ) -> Self {
        Self {
            runtime_id,
            epoch,
            registration_identity,
        }
    }

    /// Return the runtime that owns this event domain.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_runtime::EventDomainId;
    ///
    /// fn inspect(domain: EventDomainId) {
    ///     let _runtime = domain.runtime_id();
    /// }
    /// ```
    #[must_use]
    pub const fn runtime_id(self) -> RuntimeId {
        self.runtime_id
    }

    /// Return the immutable configuration epoch that published this domain.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_runtime::EventDomainId;
    ///
    /// fn inspect(domain: EventDomainId) {
    ///     let _epoch = domain.epoch();
    /// }
    /// ```
    #[must_use]
    pub const fn epoch(self) -> RuntimeEpoch {
        self.epoch
    }

    /// Return the frozen direct-engine registration identity for this domain.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_runtime::EventDomainId;
    ///
    /// fn inspect(domain: EventDomainId) {
    ///     let _registration = domain.registration_identity();
    /// }
    /// ```
    #[must_use]
    pub const fn registration_identity(self) -> RegistrationIdentity {
        self.registration_identity
    }

    #[cfg(test)]
    pub(crate) const fn runtime_created_for_test(
        runtime_id: RuntimeId,
        epoch: RuntimeEpoch,
        registration_identity: RegistrationIdentity,
    ) -> Self {
        Self::new(runtime_id, epoch, registration_identity)
    }
}

/// Classifies the runtime boundary at which event-domain provenance is
/// validated.
///
/// The value is semantic control data for EventDomainError; provider
/// function names are deliberately not part of this contract.
///
/// # Examples
///
/// ```
/// use tenferro_runtime::EventDomainOperation;
///
/// assert_eq!(EventDomainOperation::Enqueue, EventDomainOperation::Enqueue);
/// ```
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum EventDomainOperation {
    /// A driver is beginning a run for a frozen domain.
    BeginRun,
    /// A run is admitting dependencies and a launch.
    Enqueue,
    /// A run is being retired after all submitted work.
    Drain,
    /// The scheduler is host-bridging a source completion for a transfer.
    TransferBridge,
    /// The scheduler is validating a returned completion token.
    ValidateCompletion,
}

impl fmt::Display for EventDomainOperation {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = match self {
            Self::BeginRun => "begin run",
            Self::Enqueue => "enqueue",
            Self::Drain => "drain",
            Self::TransferBridge => "transfer bridge",
            Self::ValidateCompletion => "validate completion",
        };
        formatter.write_str(name)
    }
}

/// Structured event-domain admission and provenance failure.
///
/// Every provenance mismatch retains the expected and actual domains together
/// with the operation and optional scheduled-node context; a missing-driver
/// failure identifies the unavailable domain directly. Providers use the same
/// vocabulary for direct admission failures.
///
/// # Examples
///
/// ```
/// use tenferro_runtime::runtime::EventDomainError;
///
/// fn inspect(error: &EventDomainError) {
///     let _ = error;
/// }
/// ```
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum EventDomainError {
    /// The scheduler reached a domain for which no driver run was registered.
    #[error("event domain {domain:?} has no registered driver")]
    MissingDriver {
        /// Event domain whose driver run was unavailable.
        domain: EventDomainId,
    },
    /// A driver returned a run for a domain other than the requested domain.
    #[error(
        "{operation} node {node_index:?} returned run domain {actual:?}, expected {expected:?}"
    )]
    RunDomainMismatch {
        /// Operation validating the run.
        operation: EventDomainOperation,
        /// Scheduled node, when the validation belongs to a node.
        node_index: Option<usize>,
        /// Domain requested by the runtime.
        expected: EventDomainId,
        /// Domain reported by the driver run.
        actual: EventDomainId,
    },
    /// A dependency token was not from the domain admitted at this boundary.
    #[error(
        "{operation} node {node_index:?} received dependency origin {actual:?}, expected {expected:?}"
    )]
    DependencyDomainMismatch {
        /// Operation validating the dependency.
        operation: EventDomainOperation,
        /// Scheduled node, when the validation belongs to a node.
        node_index: Option<usize>,
        /// Domain that may admit the dependency.
        expected: EventDomainId,
        /// Origin reported by the dependency token.
        actual: EventDomainId,
    },
    /// A driver returned a completion token with the wrong origin.
    #[error(
        "{operation} node {node_index:?} returned completion origin {actual:?}, expected {expected:?}"
    )]
    CompletionTokenDomainMismatch {
        /// Operation validating the completion.
        operation: EventDomainOperation,
        /// Scheduled node, when the validation belongs to a node.
        node_index: Option<usize>,
        /// Completion domain assigned by the schedule.
        expected: EventDomainId,
        /// Origin reported by the returned token.
        actual: EventDomainId,
    },
    /// A public event-domain run panicked while being explicitly retired.
    #[error("{operation} for event domain {domain:?} panicked: {message}")]
    DrainPanicked {
        /// Operation that contained the provider panic.
        operation: EventDomainOperation,
        /// Domain whose run was being retired.
        domain: EventDomainId,
        /// Safe diagnostic text extracted from the panic payload.
        message: String,
    },
    /// A token has the right origin but cannot be admitted by this provider.
    #[error(
        "{operation} node {node_index:?} cannot admit token type {token_type} for event domain {actual:?} (expected {expected:?})"
    )]
    IncompatibleTokenType {
        /// Operation validating the token.
        operation: EventDomainOperation,
        /// Scheduled node, when the validation belongs to a node.
        node_index: Option<usize>,
        /// Domain the run admits.
        expected: EventDomainId,
        /// Origin reported by the token.
        actual: EventDomainId,
        /// Provider-neutral diagnostic name of the token type.
        token_type: &'static str,
    },
    /// The scheduler's host bridge could not wait for a source completion.
    #[error(
        "{operation} node {node_index:?} failed waiting for dependency origin {actual:?} before destination domain {expected:?}: {source}"
    )]
    DependencyWaitFailed {
        /// Operation validating the transfer bridge.
        operation: EventDomainOperation,
        /// Scheduled node containing the failed bridge.
        node_index: Option<usize>,
        /// Destination domain that was not launched.
        expected: EventDomainId,
        /// Origin domain whose token failed to wait.
        actual: EventDomainId,
        /// Original host-wait failure.
        #[source]
        source: Box<dyn std::error::Error + Send + Sync + 'static>,
    },
}
