mod contract;
mod machinery;

pub use crate::runtime_identity::{
    EventDomainError, EventDomainId, EventDomainOperation, RegistrationIdentity, RuntimeEpoch,
    RuntimeId,
};
pub use contract::cache_owner::{
    CacheOwnerError, CacheOwnerFailure, CacheOwnerId, CacheStats, RuntimeCacheError,
    RuntimeCacheOwner, RuntimeStateError,
};
pub use contract::capability::{
    CoreCapabilityBundle, CoreCapabilityBundleBuilder, CorePrepareContext, DotGeneralPreparation,
    DotGeneralPrepareRequest, ElementwisePrepareRequest, ElementwiseRuntime,
    ErasedExecutionContext, IndexingPrepareRequest, IndexingRuntime, LayoutPrepareRequest,
    LayoutRuntime, PrepareCapability, PreparedOperation, PreparedOperationExecutor,
    PreparedOperationExecutorHandle, PreparedOperationHandle, PreparedOperationPlan,
    ReductionPrepareRequest, ReductionRuntime,
};
pub use contract::engine_registration::{
    assemble_executable_engine_registration, assemble_preparation_only_engine_registration,
    EngineRegistration, EngineRegistrationMetadata, ExecutableEngineRegistrationConfig,
    InputIngressContract, InputPlacementContract, InputSignatureContract,
    PreparationOnlyEngineRegistrationConfig, ResidentOutputContract, RuntimeInputContract,
};
pub(crate) use contract::engine_registration::{
    ProviderExecutableBinding, ProviderPreparationBinding,
};
pub use contract::error::{
    CoreCapabilityKind, EngineExecutionContractError, ExecutionContextMismatch,
    ExecutionPolicyError, ExtensionModuleError, InputIngressContractError, PreparationKeySummary,
    PrepareError, ProviderContractError, RegistrationKey, RuntimeConfigError,
    RuntimeReconfigureError, UnsupportedReason,
};
pub use contract::extension::{ExtensionModule, ExtensionModuleRegistrar};
pub use contract::extension_provider::{
    ExtensionEngine, ExtensionPlanningConfig, ExtensionPrepareRequest,
};
pub use contract::identity::{
    EngineId, ExecutionContextIdentity, ExtensionModuleId, HardwareClassId, IdentityError,
    IdentityKind, PreparedOperationBinding, ProviderDeviceIdentity, ProviderId,
};
pub use contract::policy::{
    CacheInFlightBehavior, Determinism, ExecutionPolicy, LayoutClass, PlacementConstraintError,
    PrepareOptions, PrepareOptionsKey, ProgramPlacementConstraint, ResolvedPlanningConfig,
    ResolvedPlanningKey, ResolvedProgramPlacement, StorageClass, TransferEndpoint,
};
pub use contract::signature::{InputSignature, InputSignatureEntry, InputSignatureError};
pub use contract::specialization::{
    InputSpecializationProjection, InputSpecializationRequirements,
    InputSpecializationRequirementsBuilder, InputSpecializationRequirementsError, LayoutProjection,
    LayoutSpecialization, MinimumInputRequirements, PlacementProjection, PlacementSpecialization,
    RankRequirement, SpecializationError, SpecializationProjection, SpecializationRequirements,
};
pub use machinery::cache::{PreparedPlanCacheLimits, PreparedPlanCacheStats, RuntimeCacheStats};
pub use machinery::engine::{EngineTarget, ExecutionEngine, Output};
pub use machinery::event_domain::{
    EventDomainDriver, EventDomainRun, EventToken, ImmediateEventDomainDriver,
};
pub use machinery::execution::Prepared;
pub use machinery::extension_destination::PreparedExtensionDestination;
pub use machinery::handle::{Runtime, RuntimeConfigBuilder};
#[doc(hidden)]
pub use machinery::light::{
    LightInputSpec, LightKernel, LightKernelFn, LightKernelLayout, LightKernelRequest,
};
pub use machinery::preparation::PreparedSubprograms;
pub use machinery::snapshot::{EngineSnapshotView, RuntimeConfigSnapshot, RuntimeReconfiguration};
pub(crate) use machinery::subprogram_run;
pub(crate) use machinery::transfer::{
    FrozenTransferRegistry, ResolvedTransferEndpoint, ResolvedTransferRoute, TransferRoute,
};
pub use machinery::transfer::{
    TransferError, TransferProvider, TransferProviderContractError, TransferRequest,
};

#[cfg(test)]
mod tests;
