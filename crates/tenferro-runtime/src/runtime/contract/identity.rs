use std::any::TypeId;
use std::sync::Arc;

use crate::runtime::{RegistrationIdentity, RuntimeEpoch, RuntimeId};

/// Validated namespaced identity of an execution engine.
///
/// # Examples
///
/// ```
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// use tenferro_runtime::EngineId;
///
/// assert_eq!(EngineId::new("tenferro.cpu.v1")?.as_str(), "tenferro.cpu.v1");
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct EngineId(Arc<str>);

impl EngineId {
    /// Validate a lowercase ASCII namespaced engine identifier.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_runtime::EngineId;
    ///
    /// assert!(EngineId::new("tenferro.cpu").is_ok());
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`IdentityError`] with [`IdentityKind::Engine`] when `value`
    /// does not match the lowercase ASCII namespaced identifier grammar.
    pub fn new(value: impl Into<Arc<str>>) -> Result<Self, IdentityError> {
        validate_identifier(value.into(), IdentityKind::Engine).map(Self)
    }

    /// Borrow the validated identifier text.
    ///
    /// # Examples
    ///
    /// ```
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// use tenferro_runtime::EngineId;
    ///
    /// assert_eq!(EngineId::new("tenferro.cpu")?.as_str(), "tenferro.cpu");
    /// # Ok(())
    /// # }
    /// ```
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// Validated namespaced identity of a runtime provider.
///
/// A provider ID identifies the implementation namespace in the runtime
/// control plane. It is deliberately distinct from tensor placement metadata.
///
/// # Examples
///
/// ```
/// use tenferro_runtime::ProviderId;
///
/// assert_eq!(ProviderId::new("tenferro.cpu")?.as_str(), "tenferro.cpu");
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct ProviderId(Arc<str>);

impl ProviderId {
    /// Validate a lowercase ASCII namespaced provider identifier.
    ///
    /// # Errors
    ///
    /// Returns [`IdentityError`] with [`IdentityKind::Provider`] when `value`
    /// does not match the lowercase ASCII namespaced identifier grammar.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_runtime::ProviderId;
    ///
    /// assert!(ProviderId::new("tenferro.cuda").is_ok());
    /// ```
    pub fn new(value: impl Into<Arc<str>>) -> Result<Self, IdentityError> {
        validate_identifier(value.into(), IdentityKind::Provider).map(Self)
    }

    /// Borrow the validated provider identifier text.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_runtime::ProviderId;
    ///
    /// assert_eq!(ProviderId::new("tenferro.cuda")?.as_str(), "tenferro.cuda");
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// Immutable runtime-control-plane binding of a provider to one physical target.
///
/// The target identity is opaque to the runtime and is canonicalized by the
/// provider. It is not [`tenferro_tensor::DeviceId`] or tensor placement data.
/// This immutable provider/target pair is the durable identity carried by
/// runtime snapshots, execution locations, and transfer requests.
/// Because this value appears in structured diagnostics and debug output, it
/// accepts nonempty ASCII graphic text (no controls, whitespace, or Unicode
/// confusables). Providers that need byte-level or Unicode identities must
/// first canonicalize them into an escaped diagnostic-safe ASCII form.
/// Equality, ordering, and hashing include both the provider and target.
///
/// # Examples
///
/// ```
/// use tenferro_runtime::{ProviderDeviceIdentity, ProviderId};
///
/// let identity = ProviderDeviceIdentity::new(ProviderId::new("tenferro.cuda")?, "device-0")?;
/// assert_eq!(identity.provider_id().as_str(), "tenferro.cuda");
/// assert_eq!(identity.target_identity(), "device-0");
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct ProviderDeviceIdentity {
    provider_id: ProviderId,
    target_identity: Arc<str>,
}

impl ProviderDeviceIdentity {
    /// Construct a provider binding from a validated provider and opaque target.
    ///
    /// # Errors
    ///
    /// Returns [`IdentityError`] with [`IdentityKind::ProviderTarget`] when the
    /// provider-canonical target identity is empty or is not ASCII graphic
    /// text. Target text is deliberately diagnostic-safe; opaque
    /// provider-specific byte or Unicode identities must be encoded by the
    /// provider before construction.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_runtime::{ProviderDeviceIdentity, ProviderId};
    ///
    /// let identity = ProviderDeviceIdentity::new(
    ///     ProviderId::new("tenferro.cpu")?,
    ///     "host-0",
    /// )?;
    /// assert_eq!(identity.target_identity(), "host-0");
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn new(
        provider_id: ProviderId,
        target_identity: impl Into<Arc<str>>,
    ) -> Result<Self, IdentityError> {
        let target_identity = target_identity.into();
        if target_identity.is_empty()
            || !target_identity
                .chars()
                .all(|character| character.is_ascii_graphic())
        {
            return Err(IdentityError::malformed(IdentityKind::ProviderTarget));
        }
        Ok(Self {
            provider_id,
            target_identity,
        })
    }

    /// Return the validated provider namespace.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_runtime::{ProviderDeviceIdentity, ProviderId};
    ///
    /// let provider = ProviderId::new("tenferro.cpu")?;
    /// let identity = ProviderDeviceIdentity::new(provider.clone(), "host-0")?;
    /// assert_eq!(identity.provider_id(), &provider);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn provider_id(&self) -> &ProviderId {
        &self.provider_id
    }

    /// Return the provider-canonical opaque target identity.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_runtime::{ProviderDeviceIdentity, ProviderId};
    ///
    /// let identity = ProviderDeviceIdentity::new(ProviderId::new("tenferro.cpu")?, "host-0")?;
    /// assert_eq!(identity.target_identity(), "host-0");
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn target_identity(&self) -> &str {
        &self.target_identity
    }
}

/// Validated namespaced identity of a hardware class.
///
/// # Examples
///
/// ```
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// use tenferro_runtime::HardwareClassId;
///
/// assert_eq!(HardwareClassId::new("tenferro.cpu.host")?.as_str(), "tenferro.cpu.host");
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct HardwareClassId(Arc<str>);

impl HardwareClassId {
    /// Validate a lowercase ASCII namespaced hardware-class identifier.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_runtime::HardwareClassId;
    ///
    /// assert!(HardwareClassId::new("tenferro.cpu").is_ok());
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`IdentityError`] with [`IdentityKind::HardwareClass`] when
    /// `value` does not match the lowercase ASCII namespaced identifier grammar.
    pub fn new(value: impl Into<Arc<str>>) -> Result<Self, IdentityError> {
        validate_identifier(value.into(), IdentityKind::HardwareClass).map(Self)
    }

    /// Borrow the validated identifier text.
    ///
    /// # Examples
    ///
    /// ```
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// use tenferro_runtime::HardwareClassId;
    ///
    /// assert_eq!(HardwareClassId::new("tenferro.cpu")?.as_str(), "tenferro.cpu");
    /// # Ok(())
    /// # }
    /// ```
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// Type identity of an execution context without retaining a context value.
///
/// # Examples
///
/// ```
/// use tenferro_runtime::ExecutionContextIdentity;
///
/// assert_eq!(ExecutionContextIdentity::of::<u64>().type_name(), std::any::type_name::<u64>());
/// ```
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct ExecutionContextIdentity {
    type_id: TypeId,
    type_name: &'static str,
}

impl ExecutionContextIdentity {
    /// Return the identity of a `'static` context type.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_runtime::ExecutionContextIdentity;
    ///
    /// assert_eq!(ExecutionContextIdentity::of::<u64>(), ExecutionContextIdentity::of::<u64>());
    /// ```
    pub fn of<T: 'static>() -> Self {
        Self {
            type_id: TypeId::of::<T>(),
            type_name: std::any::type_name::<T>(),
        }
    }

    /// Return the diagnostic name of the context type.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_runtime::ExecutionContextIdentity;
    ///
    /// assert_eq!(ExecutionContextIdentity::of::<u64>().type_name(), std::any::type_name::<u64>());
    /// ```
    pub fn type_name(&self) -> &'static str {
        self.type_name
    }
}

pub(in crate::runtime) fn validate_identifier(
    value: Arc<str>,
    kind: IdentityKind,
) -> Result<Arc<str>, IdentityError> {
    let valid = value.is_ascii()
        && value.split('.').count() >= 2
        && value.split('.').all(valid_identifier_component);
    valid
        .then_some(value)
        .ok_or_else(|| IdentityError::malformed(kind))
}

fn valid_identifier_component(component: &str) -> bool {
    let bytes = component.as_bytes();
    match bytes {
        [single] => single.is_ascii_lowercase() || single.is_ascii_digit(),
        [first, middle @ .., last] => {
            (first.is_ascii_lowercase() || first.is_ascii_digit())
                && (last.is_ascii_lowercase() || last.is_ascii_digit())
                && middle.iter().all(|byte| {
                    byte.is_ascii_lowercase()
                        || byte.is_ascii_digit()
                        || matches!(byte, b'-' | b'_')
                })
        }
        [] => false,
    }
}

/// Classifies a malformed runtime identifier without retaining its input.
///
/// # Examples
///
/// ```
/// use tenferro_runtime::EngineId;
///
/// let error = EngineId::new("not namespaced").unwrap_err();
/// assert_eq!(error.kind(), tenferro_runtime::IdentityKind::Engine);
/// ```
#[derive(Clone, Debug, Eq, PartialEq, thiserror::Error)]
#[error("malformed {kind:?} identifier")]
pub struct IdentityError {
    kind: IdentityKind,
}

impl IdentityError {
    /// Return the kind of identifier that failed validation.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_runtime::{EngineId, IdentityKind};
    ///
    /// assert_eq!(EngineId::new("engine").unwrap_err().kind(), IdentityKind::Engine);
    /// ```
    pub fn kind(&self) -> IdentityKind {
        self.kind
    }

    pub(in crate::runtime) const fn malformed(kind: IdentityKind) -> Self {
        Self { kind }
    }
}

/// Identifies the runtime namespace validated by an opaque identifier.
///
/// # Examples
///
/// ```
/// use tenferro_runtime::IdentityKind;
///
/// assert_eq!(IdentityKind::CacheOwner, IdentityKind::CacheOwner);
/// ```
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
#[non_exhaustive]
pub enum IdentityKind {
    /// An execution engine identifier.
    Engine,
    /// A provider identifier.
    Provider,
    /// A provider-canonical physical target identity.
    ProviderTarget,
    /// A hardware-class identifier.
    HardwareClass,
    /// A storage-class identifier.
    StorageClass,
    /// A layout-class identifier.
    LayoutClass,
    /// A runtime cache-owner identifier.
    CacheOwner,
    /// An extension module identifier.
    ExtensionModule,
}

/// Validated extension module identifier.
///
/// # Examples
///
/// ```
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// use tenferro_runtime::ExtensionModuleId;
///
/// assert_eq!(ExtensionModuleId::new("tenferro.module.test")?.as_str(), "tenferro.module.test");
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct ExtensionModuleId(Arc<str>);

impl ExtensionModuleId {
    /// Validate a lowercase ASCII namespaced extension module identifier.
    ///
    /// # Errors
    ///
    /// Returns [`IdentityError`] when `value` does not match the runtime
    /// identifier grammar.
    pub fn new(value: impl Into<Arc<str>>) -> Result<Self, IdentityError> {
        validate_identifier(value.into(), IdentityKind::ExtensionModule).map(Self)
    }

    /// Borrow the validated identifier text.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// Runtime-created immutable binding for one prepared operation.
///
/// A1 has no public constructor. B0/C1 provide the runtime creation path.
///
/// # Examples
///
/// ```
/// use std::fmt::Debug;
/// use tenferro_runtime::PreparedOperationBinding;
///
/// fn requires_debug<T: Debug>() {}
/// requires_debug::<PreparedOperationBinding>();
/// ```
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct PreparedOperationBinding {
    runtime_id: RuntimeId,
    epoch: RuntimeEpoch,
    engine_id: crate::runtime::EngineId,
    registration_identity: RegistrationIdentity,
    context_identity: ExecutionContextIdentity,
    hardware_class: HardwareClassId,
}

impl PreparedOperationBinding {
    #[allow(dead_code)]
    pub(crate) fn new(
        runtime_id: RuntimeId,
        epoch: RuntimeEpoch,
        engine_id: crate::runtime::EngineId,
        registration_identity: RegistrationIdentity,
        context_identity: ExecutionContextIdentity,
        hardware_class: HardwareClassId,
    ) -> Self {
        Self {
            runtime_id,
            epoch,
            engine_id,
            registration_identity,
            context_identity,
            hardware_class,
        }
    }

    /// Return the runtime identity that created this binding.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::fmt::Debug;
    /// use tenferro_runtime::PreparedOperationBinding;
    ///
    /// fn requires_debug<T: Debug>() {}
    /// requires_debug::<PreparedOperationBinding>();
    /// ```
    pub fn runtime_id(&self) -> RuntimeId {
        self.runtime_id
    }

    /// Return the immutable runtime epoch that created this binding.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::fmt::Debug;
    /// use tenferro_runtime::PreparedOperationBinding;
    ///
    /// fn requires_debug<T: Debug>() {}
    /// requires_debug::<PreparedOperationBinding>();
    /// ```
    pub fn epoch(&self) -> RuntimeEpoch {
        self.epoch
    }

    /// Return the selected engine identifier.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::fmt::Debug;
    /// use tenferro_runtime::PreparedOperationBinding;
    ///
    /// fn requires_debug<T: Debug>() {}
    /// requires_debug::<PreparedOperationBinding>();
    /// ```
    pub fn engine_id(&self) -> &crate::runtime::EngineId {
        &self.engine_id
    }

    /// Return the runtime-local engine registration identity.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::fmt::Debug;
    /// use tenferro_runtime::PreparedOperationBinding;
    ///
    /// fn requires_debug<T: Debug>() {}
    /// requires_debug::<PreparedOperationBinding>();
    /// ```
    pub fn registration_identity(&self) -> RegistrationIdentity {
        self.registration_identity
    }

    /// Return the execution-context type identity.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::fmt::Debug;
    /// use tenferro_runtime::PreparedOperationBinding;
    ///
    /// fn requires_debug<T: Debug>() {}
    /// requires_debug::<PreparedOperationBinding>();
    /// ```
    pub fn context_identity(&self) -> ExecutionContextIdentity {
        self.context_identity
    }

    /// Return the selected hardware-class identifier.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::fmt::Debug;
    /// use tenferro_runtime::PreparedOperationBinding;
    ///
    /// fn requires_debug<T: Debug>() {}
    /// requires_debug::<PreparedOperationBinding>();
    /// ```
    pub fn hardware_class(&self) -> &HardwareClassId {
        &self.hardware_class
    }
}
