mod cache;
mod cache_owner;
mod capability;
mod engine;
mod engine_registration;
mod error;
mod event_domain;
mod execution;
mod extension;
mod extension_provider;
mod handle;
mod identity;
mod policy;
mod preparation;
mod prepare_memo;
mod prepared_extension;
mod region;
mod schedule;
mod signature;
mod snapshot;
mod specialization;
mod transfer;

pub use crate::runtime_identity::{
    EventDomainError, EventDomainId, EventDomainOperation, RegistrationIdentity, RuntimeEpoch,
    RuntimeId,
};
pub use cache::{PreparedPlanCacheLimits, PreparedPlanCacheStats, RuntimeCacheStats};
pub use cache_owner::{
    CacheOwnerError, CacheOwnerFailure, CacheOwnerId, CacheStats, RuntimeCacheError,
    RuntimeCacheOwner, RuntimeStateError,
};
pub use capability::{
    CoreCapabilityBundle, CoreCapabilityBundleBuilder, CorePrepareContext, DotGeneralPreparation,
    DotGeneralPrepareRequest, ElementwisePrepareRequest, ElementwiseRuntime,
    ErasedExecutionContext, IndexingPrepareRequest, IndexingRuntime, LayoutPrepareRequest,
    LayoutRuntime, PrepareCapability, PreparedOperation, PreparedOperationExecutor,
    PreparedOperationExecutorHandle, PreparedOperationHandle, PreparedOperationPlan,
    ReductionPrepareRequest, ReductionRuntime,
};
pub use engine::{EngineTarget, ExecutionEngine, Output};
pub use engine_registration::{
    assemble_executable_engine_registration, assemble_preparation_only_engine_registration,
    EngineRegistration, EngineRegistrationMetadata, ExecutableEngineRegistrationConfig,
    InputIngressContract, InputPlacementContract, InputSignatureContract,
    PreparationOnlyEngineRegistrationConfig, ResidentOutputContract, RuntimeInputContract,
};
pub(crate) use engine_registration::{ProviderExecutableBinding, ProviderPreparationBinding};
pub use error::{
    CoreCapabilityKind, EngineExecutionContractError, ExecutionContextMismatch,
    ExecutionPolicyError, ExtensionModuleError, InputIngressContractError, PreparationKeySummary,
    PrepareError, ProviderContractError, RegistrationKey, RuntimeConfigError,
    RuntimeReconfigureError, UnsupportedReason,
};
pub use event_domain::{EventDomainDriver, EventDomainRun, EventToken, ImmediateEventDomainDriver};
pub use execution::Prepared;
pub use extension::{ExtensionModule, ExtensionModuleRegistrar};
pub use extension_provider::{ExtensionEngine, ExtensionPlanningConfig, ExtensionPrepareRequest};
pub use handle::{Runtime, RuntimeConfigBuilder};
pub use identity::{
    EngineId, ExecutionContextIdentity, ExtensionModuleId, HardwareClassId, IdentityError,
    IdentityKind, PreparedOperationBinding, ProviderDeviceIdentity, ProviderId,
};
pub use policy::{
    CacheInFlightBehavior, Determinism, ExecutionPolicy, LayoutClass, PlacementConstraintError,
    PrepareOptions, PrepareOptionsKey, ProgramPlacementConstraint, ResolvedPlanningConfig,
    ResolvedPlanningKey, ResolvedProgramPlacement, StorageClass, TransferEndpoint,
};
pub use signature::{InputSignature, InputSignatureEntry, InputSignatureError};
pub use snapshot::{EngineSnapshotView, RuntimeConfigSnapshot, RuntimeReconfiguration};
pub use specialization::{
    InputSpecializationProjection, InputSpecializationRequirements,
    InputSpecializationRequirementsBuilder, InputSpecializationRequirementsError, LayoutProjection,
    LayoutSpecialization, PlacementProjection, PlacementSpecialization, RankRequirement,
    SpecializationError, SpecializationProjection, SpecializationRequirements,
};
pub(crate) use transfer::{
    FrozenTransferRegistry, ResolvedTransferEndpoint, ResolvedTransferRoute, TransferRoute,
};
pub use transfer::{
    TransferError, TransferProvider, TransferProviderContractError, TransferRequest,
};

#[cfg(test)]
mod tests;
