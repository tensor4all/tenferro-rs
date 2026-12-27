//! Traced graph runtime and extension dispatch infrastructure for tenferro.
//!
//! This crate owns graph construction, lowering to execution IR, graph
//! execution, and backend-parametric extension runtime dispatch. Standard
//! operations are lowered through the runtime's internal operation vocabulary;
//! tensor storage and backend kernels live in `tenferro-tensor`.
//!
//! Use this crate directly when you want concrete tensor helpers or reusable
//! traced graph execution without depending on `tenferro-ad`. Start with
//! [`TypedTensor`] when the scalar type is fixed in Rust, [`Tensor`] when dtype
//! is selected at runtime, and [`TracedTensor`] plus [`GraphCompiler`] and
//! [`Runtime`] when the same expression should be compiled once and run
//! repeatedly. Operation-family crates such as `tenferro-linalg`
//! (and `tenferro-einsum` / `tenferro-fft` from tenferro-sci-rs) register extension runtimes through
//! runtime engine registrations when compiled execution reaches those
//! operations.
//!
//! User-facing guides live at
//! <https://tensor4all.org/tenferro-rs/guides/choosing-an-api.html> and
//! <https://tensor4all.org/tenferro-rs/guides/execution-models.html>.
//!
//! `add` has no settings, so it has no options type and no `_with` form; only
//! operations with semantic options (such as `dot_general`) have one:
//!
//! ```compile_fail,E0599
//! use tenferro_cpu::CpuEngine;
//! use tenferro_runtime::{CoreOps, Tensor};
//!
//! let a = Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0]).unwrap();
//! let _ = a.add_with(&a, &mut CpuEngine::serial());
//! ```
//!
//! ```compile_fail,E0432
//! use tenferro_runtime::AddOptions;
//! ```
//!
//! # Examples
//!
//! ```rust
//! use tenferro_cpu::CpuEngine;
//! use tenferro_runtime::{TraceContext, ExecutionEngine, GraphCompiler, Runtime, TracedTensor};
//!
//! let trace = TraceContext::new();
//! let x = trace.from_vec_col_major(vec![2], vec![1.0_f64, 2.0]).unwrap();
//! let y = (&x + &x).unwrap();
//! let mut compiler = GraphCompiler::new();
//! let program = compiler.compile(&[&y], &[]).unwrap();
//! // One caller-held engine runs every slot of the prepared program.
//! let mut engine = CpuEngine::serial();
//! let mut builder = Runtime::builder();
//! builder
//!     .register_engine(tenferro_cpu::runtime_engine_registration(&engine).unwrap())
//!     .unwrap();
//! let runtime = builder.build().unwrap();
//! let prepared = runtime.prepare(&program, &[], &[engine.target()]).unwrap();
//! let out = runtime
//!     .run(&mut [&mut engine], &prepared, &[])
//!     .unwrap()
//!     .pop()
//!     .unwrap()
//!     .into_tensor(&mut engine)
//!     .unwrap();
//! assert_eq!(out.as_slice::<f64>().unwrap(), &[2.0, 4.0]);
//! ```

#[doc(hidden)]
pub mod ad_support;
mod api;
mod checkpoint;
mod compiler;
#[doc(hidden)]
pub mod composite;
pub mod error;
mod exec;
pub mod extension;
pub mod extension_cache;
mod extension_execution_context;
mod failure_reason;
mod fusible_body;
pub mod graph;
mod metadata;
pub mod prelude;
mod prepare_counters;
mod private {
    pub struct Token;
}
pub mod program;
mod row_stages;
pub mod runtime;
mod runtime_identity;
#[doc(hidden)]
pub mod scalar_semantics;
#[doc(hidden)]
pub mod scale;
mod segment;
mod shape_constraint;
mod shape_infer;
mod shape_packing;
pub mod sym_dim;
mod tensor;
mod trace;
mod trace_ops;
mod trace_record;
pub mod traced;
mod typed_tensor;

pub use api::{CoreOps, CoreRepr, SelectCondition, SelectOperand};
pub use compiler::{CompilerOptions, OptimizerConfig};

/// Semantic-to-execution lowerings run on the current thread, counted at the
/// lowering itself. Test and benchmark instrumentation (tenferro-rs#2788); not
/// stable API.
#[doc(hidden)]
#[must_use]
pub fn prepare_lowering_count() -> u64 {
    prepare_counters::lowering_count()
}

/// Frozen semantic programs compiled into a `CompiledGraph` on the current
/// thread, counted at `GraphCompiler`'s shared compile entry. Test and
/// benchmark instrumentation (tenferro-rs#3235); not stable API.
#[doc(hidden)]
#[must_use]
pub fn frozen_program_compile_count() -> u64 {
    prepare_counters::frozen_compile_count()
}

/// `Runtime::prepare` calls on the current thread, counted at the
/// `Runtime::prepare` entry (including cache-hit prepares). Test and
/// benchmark instrumentation (tenferro-rs#3235); not stable API.
#[doc(hidden)]
#[must_use]
pub fn runtime_prepare_count() -> u64 {
    prepare_counters::runtime_prepare_count()
}

/// Execution-IR optimizer pipeline runs on the current thread, counted where
/// the pipeline starts. Test and benchmark instrumentation (tenferro-rs#2788);
/// not stable API.
#[doc(hidden)]
#[must_use]
pub fn prepare_optimizer_run_count() -> u64 {
    prepare_counters::optimizer_run_count()
}

/// Prepared-plan key digests computed on the current thread, counted in the key
/// itself. Test and benchmark instrumentation (tenferro-rs#2788); not stable
/// API.
#[doc(hidden)]
#[must_use]
pub fn prepare_compact_digest_count() -> u64 {
    prepare_counters::compact_digest_count()
}

/// Structural equality checks on the current thread, counted in the equality
/// itself. Test and benchmark instrumentation (tenferro-rs#2788); not stable
/// API.
#[doc(hidden)]
#[must_use]
pub fn prepare_exact_eq_count() -> u64 {
    prepare_counters::exact_eq_count()
}
/// `Runtime::run_direct` calls on the current thread that fell back to
/// `run_cached` (the envelope path). Test and benchmark instrumentation
/// (tenferro-rs#2874); not stable API.
#[doc(hidden)]
#[must_use]
pub fn run_direct_fallback_count() -> u64 {
    prepare_counters::cached_run_count()
}

/// `Runtime::run_direct` calls on the current thread that ran without the
/// event-domain envelope. Test and benchmark instrumentation
/// (tenferro-rs#2874); not stable API.
#[doc(hidden)]
#[must_use]
pub fn run_direct_count() -> u64 {
    prepare_counters::direct_run_count()
}

/// Full `Runtime::run` calls on the current thread. Test and benchmark
/// instrumentation (tenferro-rs#2874); not stable API.
#[doc(hidden)]
#[must_use]
pub fn runtime_run_count() -> u64 {
    prepare_counters::runtime_run_count()
}

/// Instructions executed via a pre-validated light kernel on the current
/// thread. Test and benchmark instrumentation (tenferro-rs#2874 stage 3); not
/// stable API.
#[doc(hidden)]
#[must_use]
pub fn light_kernel_count() -> u64 {
    prepare_counters::light_kernel_count()
}

/// Instructions in a light program that fell back to standard dispatch on the
/// current thread. Test and benchmark instrumentation (tenferro-rs#2874 stage 3);
/// not stable API.
#[doc(hidden)]
#[must_use]
pub fn light_fallback_count() -> u64 {
    prepare_counters::light_fallback_count()
}
pub use error::{
    ContextId, Error, ErrorPhase, Result, RuntimeFailureReasonRef, ShapeConstraintEvalError,
};
pub use extension_cache::{
    ExtensionCacheKey, ExtensionCacheLimits, ExtensionCacheSelector, ExtensionCacheStore,
};
pub use extension_execution_context::ExtensionExecutionContext;
pub use graph::{CompiledGraph, GraphCompiler};
pub use runtime::{
    assemble_executable_engine_registration, assemble_preparation_only_engine_registration,
    CacheInFlightBehavior, CacheOwnerError, CacheOwnerFailure, CacheOwnerId, CoreCapabilityBundle,
    CoreCapabilityBundleBuilder, CoreCapabilityKind, CorePrepareContext, Determinism,
    DotGeneralPreparation, DotGeneralPrepareRequest, ElementwisePrepareRequest, ElementwiseRuntime,
    EngineExecutionContractError, EngineId, EngineRegistration, EngineRegistrationMetadata,
    EngineSnapshotView, EngineTarget, ErasedExecutionContext, EventDomainDriver, EventDomainError,
    EventDomainId, EventDomainOperation, EventDomainRun, EventToken,
    ExecutableEngineRegistrationConfig, ExecutionContextIdentity, ExecutionContextMismatch,
    ExecutionEngine, ExecutionPolicy, ExecutionPolicyError, ExtensionEngine, ExtensionModule,
    ExtensionModuleError, ExtensionModuleId, ExtensionModuleRegistrar, ExtensionPlanningConfig,
    ExtensionPrepareRequest, HardwareClassId, IdentityError, IdentityKind,
    ImmediateEventDomainDriver, IndexingPrepareRequest, IndexingRuntime, InputIngressContract,
    InputIngressContractError, InputPlacementContract, InputSignature, InputSignatureContract,
    InputSignatureEntry, InputSignatureError, InputSpecializationProjection,
    InputSpecializationRequirements, InputSpecializationRequirementsBuilder,
    InputSpecializationRequirementsError, LayoutClass, LayoutPrepareRequest, LayoutProjection,
    LayoutRuntime, LayoutSpecialization, MinimumInputRequirements, Output,
    PlacementConstraintError, PlacementProjection, PlacementSpecialization, PreparationKeySummary,
    PreparationOnlyEngineRegistrationConfig, PrepareCapability, PrepareError, PrepareOptions,
    PrepareOptionsKey, Prepared, PreparedExtensionDestination, PreparedOperation,
    PreparedOperationBinding, PreparedOperationExecutor, PreparedOperationExecutorHandle,
    PreparedOperationHandle, PreparedOperationPlan, PreparedPlanCacheLimits,
    PreparedPlanCacheStats, PreparedSubprograms, ProgramPlacementConstraint, ProviderContractError,
    ProviderDeviceIdentity, ProviderId, RankRequirement, ReductionPrepareRequest, ReductionRuntime,
    RegistrationIdentity, RegistrationKey, ResidentOutputContract, ResolvedPlanningConfig,
    ResolvedPlanningKey, ResolvedProgramPlacement, Runtime, RuntimeCacheError, RuntimeCacheOwner,
    RuntimeCacheStats, RuntimeConfigBuilder, RuntimeConfigError, RuntimeConfigSnapshot,
    RuntimeEpoch, RuntimeId, RuntimeInputContract, RuntimeReconfiguration, RuntimeReconfigureError,
    RuntimeStateError, SpecializationError, SpecializationProjection, SpecializationRequirements,
    StorageClass, TransferEndpoint, TransferError, TransferProvider, TransferProviderContractError,
    TransferRequest, UnsupportedReason,
};
#[doc(hidden)]
pub use runtime::{
    LightInputSpec, LightKernel, LightKernelFn, LightKernelLayout, LightKernelRequest,
};
#[doc(hidden)]
pub use shape_constraint::ShapeGuard;
pub use shape_packing::TracedSliceBuilder;
pub use sym_dim::SymDim;
pub use tenferro_ops::dim_expr::DimExpr;
/// Identifies one input slot of a traced graph.
///
/// A key is a `User` input named by a caller-supplied id, or an AD tangent
/// input (`Tangent`) that wraps the key it is differentiated with respect to.
/// A tangent key's primal data always lives at [`TensorInputKey::primal_root`].
///
/// The `Tangent` variant is `#[cfg(feature = "autodiff")]`: the public type's
/// shape therefore depends on feature unification through `tenferro-ad`.
///
/// # Examples
///
/// ```rust
/// use tenferro_runtime::TensorInputKey;
///
/// let key = TensorInputKey::User { id: 7 };
/// assert!(!key.is_tangent());
/// assert_eq!(key.primal_root(), &key);
/// ```
pub use tenferro_ops::input_key::TensorInputKey;
pub use tenferro_ops::shape_extent::ShapeExtent;
/// One operation in the standard tensor graph vocabulary.
///
/// This enum names every operation a traced program can contain: the semiring
/// core (`Add`, `Mul`, `DotGeneral`, ...), the elementwise and analytic
/// operations, shape manipulation, indexing, reductions, and the out-of-tree
/// extension carrier (`Extension`). It is the public spelling of the graph
/// operation type that graph builders and lowering layers share.
///
/// # Examples
///
/// ```rust
/// use tenferro_runtime::StdTensorOp;
///
/// let op = StdTensorOp::Add;
/// assert!(matches!(op, StdTensorOp::Add));
/// ```
pub use tenferro_ops::std_tensor_op::StdTensorOp;
pub use tenferro_ops::ShapeRelation;
pub use tenferro_tensor::{
    CacheStats, CompareDir, DType, DotGeneralConfig, Engine, GatherConfig, MemoryKind, PadConfig,
    ScatterConfig, SliceConfig, Tensor, TensorRead, TensorScalar, TensorValue, TensorView,
    TypedTensor, TypedTensorView,
};
pub use trace::{TraceContext, TraceValue, TracedGraph};
pub use trace_record::RecordedProgram;

pub use traced::TracedTensor;
