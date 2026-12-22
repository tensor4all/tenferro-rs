use std::any::Any;
use std::num::NonZeroU64;
use std::sync::Arc;

use tenferro_tensor::{
    CompareDir, DType, DotGeneralConfig, ElementwiseReadOp, Engine, GatherConfig, PadConfig,
    ScatterConfig, SliceConfig, Tensor, TensorAnalytic, TensorBuffer, TensorDeviceTransfer,
    TensorDot, TensorElementwise, TensorFusion, TensorIndexing, TensorRead, TensorReduction,
    TensorStructural, TensorWrite,
};

use super::super::{
    EngineId, EngineTarget, EventDomainId, EventDomainRun, ExecutionContextIdentity,
    ExecutionEngine, ImmediateEventDomainDriver, Output, RegistrationIdentity, RuntimeEpoch,
    RuntimeId,
};

type TensorResult<T> = tenferro_tensor::Result<T>;

/// A test engine that keeps every [`ExecutionEngine`] hook at its default.
///
/// Only the structural copy hook is real and can be made to fail; every other
/// [`Engine`] operation is unreachable because these tests exercise the
/// runtime-facing defaults, not tensor kernels.
#[derive(Debug)]
struct HookEngine {
    fail_copy: bool,
    inline_light: bool,
}

impl HookEngine {
    fn new() -> Self {
        Self {
            fail_copy: false,
            inline_light: false,
        }
    }

    fn with_failing_copy() -> Self {
        Self {
            fail_copy: true,
            inline_light: false,
        }
    }

    fn with_inline_light() -> Self {
        Self {
            fail_copy: false,
            inline_light: true,
        }
    }
}

impl ExecutionEngine for HookEngine {
    fn target(&self) -> EngineTarget {
        EngineTarget::new(
            EngineId::new("tenferro.test.engine.hooks.v1").expect("engine id"),
            ExecutionContextIdentity::of::<HookEngine>(),
            None,
        )
    }

    fn completes_launches_inline(&self) -> bool {
        self.inline_light
    }

    fn prepare_light_kernel(
        &mut self,
        request: &crate::LightKernelRequest<'_>,
    ) -> Option<crate::LightKernel> {
        if !self.inline_light {
            return None;
        }
        fn run_neg(
            _engine: &mut dyn Any,
            _kernel: &crate::LightKernel,
            inputs: &[TensorRead<'_>],
        ) -> crate::Result<Option<Tensor>> {
            let data: Vec<f64> = inputs[0]
                .as_slice::<f64>()
                .map_err(crate::Error::from)?
                .iter()
                .map(|v| -v)
                .collect();
            Tensor::from_vec_col_major(inputs[0].shape().to_vec(), data)
                .map(Some)
                .map_err(crate::Error::from)
        }
        Some(crate::LightKernel {
            call: run_neg,
            output_dims: request.output.dims.clone(),
            output_strides: request.output.strides.clone(),
            output_len: request.output.dims.iter().product(),
            output_byte_len: request.output.dims.iter().product::<usize>() * size_of::<f64>(),
            output_placement: request.output_placement.clone(),
            inputs: request
                .inputs
                .iter()
                .map(|layout| crate::LightInputSpec {
                    dims: layout.dims.clone(),
                    strides: layout.strides.clone(),
                    offset_delta: layout.offset_delta,
                    span: layout.relative_span().flatten(),
                })
                .collect(),
            thread_budget: 1,
            plan: Some(Arc::new(vec![0_u64; 16])),
            plan_heap_bytes: 16 * size_of::<u64>(),
        })
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

macro_rules! unused_engine_methods {
    ($(fn $name:ident($($arg:ident: $ty:ty),*) -> $ret:ty;)+) => {
        $(
            fn $name(&mut self, $($arg: $ty),*) -> $ret {
                $(let _ = &$arg;)*
                panic!(concat!(stringify!($name), " is not used by the engine hook tests"))
            }
        )+
    };
}

impl TensorElementwise for HookEngine {
    fn elementwise_read_into(
        &mut self,
        op: ElementwiseReadOp,
        inputs: &[TensorRead<'_>],
        out: TensorWrite<'_>,
    ) -> TensorResult<()> {
        let _ = (op, inputs, out);
        unreachable!("the elementwise into hook is not used by the engine hook tests")
    }

    fn neg_read(&mut self, input: TensorRead<'_>) -> TensorResult<Tensor> {
        let data: Vec<f64> = input.as_slice::<f64>()?.iter().map(|v| -v).collect();
        Tensor::from_vec_col_major(input.shape().to_vec(), data)
    }

    unused_engine_methods! {
        fn add_read(lhs: TensorRead<'_>, rhs: TensorRead<'_>) -> TensorResult<Tensor>;
        fn sub_read(lhs: TensorRead<'_>, rhs: TensorRead<'_>) -> TensorResult<Tensor>;
        fn mul_read(lhs: TensorRead<'_>, rhs: TensorRead<'_>) -> TensorResult<Tensor>;
        fn div_read(lhs: TensorRead<'_>, rhs: TensorRead<'_>) -> TensorResult<Tensor>;
        fn maximum_read(lhs: TensorRead<'_>, rhs: TensorRead<'_>) -> TensorResult<Tensor>;
        fn minimum_read(lhs: TensorRead<'_>, rhs: TensorRead<'_>) -> TensorResult<Tensor>;
        fn conj_read(input: TensorRead<'_>) -> TensorResult<Tensor>;
        fn abs_read(input: TensorRead<'_>) -> TensorResult<Tensor>;
        fn sign_read(input: TensorRead<'_>) -> TensorResult<Tensor>;
        fn compare_read(lhs: TensorRead<'_>, rhs: TensorRead<'_>, dir: &CompareDir) -> TensorResult<Tensor>;
        fn select_read(pred: TensorRead<'_>, on_true: TensorRead<'_>, on_false: TensorRead<'_>) -> TensorResult<Tensor>;
        fn clamp_read(input: TensorRead<'_>, lower: TensorRead<'_>, upper: TensorRead<'_>) -> TensorResult<Tensor>;
    }
}

impl tenferro_tensor::TensorRandom for HookEngine {}

impl TensorAnalytic for HookEngine {
    unused_engine_methods! {
        fn exp_read(input: TensorRead<'_>) -> TensorResult<Tensor>;
        fn log_read(input: TensorRead<'_>) -> TensorResult<Tensor>;
        fn sin_read(input: TensorRead<'_>) -> TensorResult<Tensor>;
        fn cos_read(input: TensorRead<'_>) -> TensorResult<Tensor>;
        fn tanh_read(input: TensorRead<'_>) -> TensorResult<Tensor>;
        fn sqrt_read(input: TensorRead<'_>) -> TensorResult<Tensor>;
        fn rsqrt_read(input: TensorRead<'_>) -> TensorResult<Tensor>;
        fn pow_read(lhs: TensorRead<'_>, rhs: TensorRead<'_>) -> TensorResult<Tensor>;
        fn expm1_read(input: TensorRead<'_>) -> TensorResult<Tensor>;
        fn log1p_read(input: TensorRead<'_>) -> TensorResult<Tensor>;
        fn erf_read(input: TensorRead<'_>) -> TensorResult<Tensor>;
        fn erfc_read(input: TensorRead<'_>) -> TensorResult<Tensor>;
        fn xlogy_read(lhs: TensorRead<'_>, rhs: TensorRead<'_>) -> TensorResult<Tensor>;
    }
}

impl TensorStructural for HookEngine {
    fn to_contiguous_read(&mut self, input: TensorRead<'_>) -> TensorResult<Tensor> {
        if self.fail_copy {
            return Err(tenferro_tensor::Error::unsupported(
                "HookEngine::to_contiguous_read",
                "injected copy failure",
            ));
        }
        input
            .clone()
            .tensor_view()
            .expect("a preset dtype always has the requested representation")
            .duplicate()
    }

    unused_engine_methods! {
        fn cast_read(input: TensorRead<'_>, to: DType) -> TensorResult<Tensor>;
        fn extract_diagonal_read(input: TensorRead<'_>, axis_a: usize, axis_b: usize) -> TensorResult<Tensor>;
        fn embed_diagonal_read(input: TensorRead<'_>, axis_a: usize, axis_b: usize) -> TensorResult<Tensor>;
        fn tril_read(input: TensorRead<'_>, k: i64) -> TensorResult<Tensor>;
        fn triu_read(input: TensorRead<'_>, k: i64) -> TensorResult<Tensor>;
        fn transpose_read(input: TensorRead<'_>, perm: &[usize]) -> TensorResult<Tensor>;
        fn reshape_read(input: TensorRead<'_>, shape: &[usize]) -> TensorResult<Tensor>;
        fn broadcast_in_dim_read(input: TensorRead<'_>, shape: &[usize], dims: &[usize]) -> TensorResult<Tensor>;
    }
}

impl TensorReduction for HookEngine {
    unused_engine_methods! {
        fn reduce_sum_read(input: TensorRead<'_>, axes: &[usize]) -> TensorResult<Tensor>;
        fn reduce_prod_read(input: TensorRead<'_>, axes: &[usize]) -> TensorResult<Tensor>;
        fn reduce_max_read(input: TensorRead<'_>, axes: &[usize]) -> TensorResult<Tensor>;
        fn reduce_min_read(input: TensorRead<'_>, axes: &[usize]) -> TensorResult<Tensor>;
    }
}

impl TensorIndexing for HookEngine {
    unused_engine_methods! {
        fn gather_read(operand: TensorRead<'_>, start_indices: TensorRead<'_>, config: &GatherConfig) -> TensorResult<Tensor>;
        fn scatter_read(operand: TensorRead<'_>, scatter_indices: TensorRead<'_>, updates: TensorRead<'_>, config: &ScatterConfig) -> TensorResult<Tensor>;
        fn slice_read(input: TensorRead<'_>, config: &SliceConfig) -> TensorResult<Tensor>;
        fn dynamic_slice_read(input: TensorRead<'_>, starts: TensorRead<'_>, slice_sizes: &[usize]) -> TensorResult<Tensor>;
        fn dynamic_update_slice_read(operand: TensorRead<'_>, update: TensorRead<'_>, starts: TensorRead<'_>) -> TensorResult<Tensor>;
        fn pad_read(input: TensorRead<'_>, config: &PadConfig) -> TensorResult<Tensor>;
        fn concatenate_read(inputs: &[TensorRead<'_>], axis: usize) -> TensorResult<Tensor>;
        fn reverse_read(input: TensorRead<'_>, axes: &[usize]) -> TensorResult<Tensor>;
    }
}

impl TensorDot for HookEngine {
    unused_engine_methods! {
        fn dot_general_read(lhs: TensorRead<'_>, rhs: TensorRead<'_>, config: &DotGeneralConfig) -> TensorResult<Tensor>;
    }
}

impl TensorFusion for HookEngine {}
impl TensorBuffer for HookEngine {}

impl TensorDeviceTransfer for HookEngine {
    unused_engine_methods! {
        fn download_to_host(tensor: TensorRead<'_>) -> TensorResult<Tensor>;
        fn upload_host_tensor(tensor: TensorRead<'_>) -> TensorResult<Tensor>;
    }
}

impl tenferro_tensor::SessionCachedDot for HookEngine {}
impl Engine for HookEngine {}

fn test_domain(value: u64) -> EventDomainId {
    EventDomainId::runtime_created_for_test(
        RuntimeId::from_nonzero(NonZeroU64::new(value).expect("runtime id")),
        RuntimeEpoch::from_nonzero(NonZeroU64::new(value + 1).expect("runtime epoch")),
        RegistrationIdentity::new(
            NonZeroU64::new(value + 2).expect("registration issuer"),
            NonZeroU64::new(value + 3).expect("registration ordinal"),
        ),
    )
}

#[test]
fn engine_target_accessors_expose_the_allocation_domain() {
    let domain = tenferro_tensor::AllocationDomainId::fresh();
    let engine_id = EngineId::new("tenferro.test.engine.hooks.v1").expect("engine id");
    let target = EngineTarget::new(
        engine_id.clone(),
        ExecutionContextIdentity::of::<HookEngine>(),
        Some(domain),
    );

    assert_eq!(target.engine_id(), &engine_id);
    assert_eq!(
        target.context_identity(),
        ExecutionContextIdentity::of::<HookEngine>()
    );
    assert_eq!(target.allocation_domain(), Some(domain));
}

#[test]
fn execution_engine_defaults_keep_no_caches_or_broken_state_and_drain_immediately() {
    let mut engine = HookEngine::new();

    let caches = engine.take_extension_caches();
    assert!(caches.is_empty());
    engine.restore_extension_caches(caches);
    engine.mark_broken();
    assert!(!engine.is_broken(), "the default keeps no broken state");

    let driver = engine.event_domain_driver();
    let domain = test_domain(11);
    let run = driver.begin_run(domain).expect("immediate run");
    assert_eq!(run.domain(), domain);
    engine.retire_run(run).expect("immediate run drains");
}

#[derive(Debug)]
struct FailingRun {
    domain: EventDomainId,
}

impl EventDomainRun for FailingRun {
    fn domain(&self) -> EventDomainId {
        self.domain
    }

    fn enqueue(
        &mut self,
        _dependencies: &[Arc<dyn super::super::EventToken>],
        _launch: &mut dyn FnMut() -> crate::Result<()>,
    ) -> crate::Result<Arc<dyn super::super::EventToken>> {
        unreachable!("the failing run is only retired")
    }

    fn drain(&mut self) -> crate::Result<()> {
        Err(crate::Error::runtime_state(
            "engine-hook-test-failing-run",
            crate::ErrorPhase::Execution,
            "injected drain failure",
        ))
    }
}

#[test]
fn retire_run_propagates_the_run_drain_error() {
    let mut engine = HookEngine::new();
    let error = engine
        .retire_run(Box::new(FailingRun {
            domain: test_domain(21),
        }))
        .expect_err("the injected drain failure must propagate");
    assert!(matches!(
        error,
        crate::Error::RuntimeState {
            op: "engine-hook-test-failing-run",
            message,
            ..
        } if message == "injected drain failure"
    ));
}

#[test]
fn output_read_into_owned_and_debug_cover_both_variants() {
    let tensor = Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0]).expect("tensor");
    let borrowed = Output::Borrowed(TensorRead::from_tensor(&tensor));
    assert_eq!(borrowed.read().shape(), &[2]);
    assert!(borrowed.into_owned().is_none());

    let owned =
        Output::Owned(Tensor::from_vec_col_major(vec![1], vec![3.0_f64]).expect("owned tensor"));
    assert_eq!(owned.read().shape(), &[1]);
    assert_eq!(
        owned
            .into_owned()
            .expect("owned output")
            .as_slice::<f64>()
            .expect("f64"),
        &[3.0]
    );

    let owned_debug = format!(
        "{:?}",
        Output::Owned(Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0]).expect("tensor"))
    );
    assert!(owned_debug.contains("Output::Owned"));
    assert!(owned_debug.contains("shape"));
    let borrowed_debug = format!("{:?}", Output::Borrowed(TensorRead::from_tensor(&tensor)));
    assert!(borrowed_debug.contains("Output::Borrowed"));
    assert!(borrowed_debug.contains("shape"));
}

#[test]
fn output_into_tensor_copies_borrowed_outputs_and_propagates_copy_errors() {
    let mut engine = HookEngine::new();
    let tensor = Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0]).expect("tensor");

    let copied = Output::Borrowed(TensorRead::from_tensor(&tensor))
        .into_tensor(&mut engine)
        .expect("borrowed output copies through the engine");
    assert_eq!(copied.as_slice::<f64>().expect("f64"), &[1.0, 2.0]);

    let owned = Output::Owned(
        Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0]).expect("owned tensor"),
    )
    .into_tensor(&mut engine)
    .expect("owned output needs no copy");
    assert_eq!(owned.as_slice::<f64>().expect("f64"), &[1.0, 2.0]);

    let mut failing = HookEngine::with_failing_copy();
    let error = Output::Borrowed(TensorRead::from_tensor(&tensor))
        .into_tensor(&mut failing)
        .expect_err("the engine copy failure must propagate");
    assert!(matches!(
        error,
        tenferro_tensor::Error::Unsupported {
            op: "HookEngine::to_contiguous_read",
            ..
        }
    ));
}

#[test]
fn immediate_event_domain_driver_is_the_default_driver() {
    let engine = HookEngine::new();
    let driver = engine.event_domain_driver();
    assert!(driver.supports_scoped_read_only());
    let _ = ImmediateEventDomainDriver::new();
}

#[test]
fn non_inline_engine_builds_no_light_record_and_falls_back_to_run_cached() {
    use tenferro_ops::dim_expr::DimExpr;

    use crate::program::{CoreSemanticOp, ProgramInputSpec, SemanticProgramBuilder};
    use crate::runtime::contract::engine_registration::ExecutableEngineContract;
    use crate::runtime::{
        CoreCapabilityBundle, ElementwisePrepareRequest, ElementwiseRuntime, EngineRegistration,
        HardwareClassId, InputIngressContract, InputPlacementContract, InputSignatureContract,
        PrepareCapability, PrepareError, PreparedOperation, PreparedOperationBinding,
        PreparedOperationPlan, ProviderDeviceIdentity, ProviderExecutableBinding, ProviderId,
        ResidentOutputContract, RuntimeInputContract, StorageClass,
    };
    use crate::{GraphCompiler, Runtime};

    #[derive(Debug)]
    struct DummyPrepared {
        binding: PreparedOperationBinding,
    }

    impl PreparedOperation for DummyPrepared {
        fn binding(&self) -> &PreparedOperationBinding {
            &self.binding
        }

        fn retained_bytes(&self) -> usize {
            0
        }
    }

    #[derive(Debug)]
    struct TestElementwise;

    impl ElementwiseRuntime for TestElementwise {
        fn prepare(
            &self,
            request: ElementwisePrepareRequest<'_>,
        ) -> Result<PrepareCapability, PrepareError> {
            Ok(PrepareCapability::Prepared(
                PreparedOperationPlan::metadata(Arc::new(DummyPrepared {
                    binding: request.context().binding().clone(),
                })),
            ))
        }
    }

    let mut engine = HookEngine::new();
    assert!(!engine.completes_launches_inline());
    let target = engine.target();
    let mut caps = CoreCapabilityBundle::builder();
    caps.elementwise(Arc::new(TestElementwise));
    let host = StorageClass::new("tenferro.test.host").expect("storage");
    let ingress = InputIngressContract::new(
        InputPlacementContract::new(|_, _| true),
        InputSignatureContract::new(|_, _, _, _| true),
        RuntimeInputContract::new(|_, _| true),
        ResidentOutputContract::new(|_, _| true),
    );
    let registration = EngineRegistration::executable(
        ProviderExecutableBinding::new(
            target.engine_id().clone(),
            HardwareClassId::new("tenferro.cpu.host").expect("hw"),
            vec![host.clone()].into(),
            host,
            ExecutableEngineContract::new(
                ProviderDeviceIdentity::new(
                    ProviderId::new("tenferro.test.non_inline").expect("provider"),
                    "hook:0",
                )
                .expect("device"),
                target.context_identity(),
                caps.build(),
                ingress,
            ),
        )
        .expect("binding"),
    );
    let mut rb = Runtime::builder();
    rb.register_engine(registration).expect("register");
    let rt = rb.build().expect("build runtime");

    let mut b = SemanticProgramBuilder::new();
    let x = b
        .input(ProgramInputSpec::new(DType::F64, [DimExpr::Const(3)]))
        .expect("input");
    let y = b.add_op(CoreSemanticOp::Neg, &[x]).expect("neg")[0];
    let frozen = b.finish(&[y]).expect("finish");
    let g = GraphCompiler::new()
        .compile_frozen_program(&frozen)
        .expect("compile");

    let input = Tensor::from_vec_col_major(vec![3], vec![1.0_f64, -2.0, 3.5]).expect("tensor");
    let reads = [TensorRead::from_tensor(&input)];
    let prepared = rt
        .prepare(&g, &reads, std::slice::from_ref(&target))
        .expect("prepare");

    let (d0, f0, h0) = (
        crate::run_direct_count(),
        crate::run_direct_fallback_count(),
        crate::light_kernel_count(),
    );
    let out = rt
        .run_direct(&mut engine, &prepared, &reads)
        .expect("run_direct falls back cleanly");
    assert_eq!(crate::run_direct_count() - d0, 0);
    assert_eq!(crate::run_direct_fallback_count() - f0, 1);
    assert_eq!(crate::light_kernel_count() - h0, 0);
    assert!(!prepared.has_light_program());
    let tensor = out[0].read().as_tensor().expect("owned");
    assert_eq!(tensor.as_slice::<f64>().expect("f64"), &[-1.0, 2.0, -3.5]);
}

#[test]
fn prepared_retained_bytes_counts_input_keys_projection_once_and_lazy_light_program() {
    use std::mem::{size_of, size_of_val};
    use std::sync::OnceLock;

    use crate::runtime::contract::engine_registration::ExecutableEngineContract;
    use crate::runtime::machinery::light::LightProgram;
    use crate::runtime::machinery::preparation::specialization_projection_retained_bytes;
    use crate::runtime::{
        CoreCapabilityBundle, ElementwisePrepareRequest, ElementwiseRuntime, EngineRegistration,
        HardwareClassId, InputIngressContract, InputPlacementContract, InputSignature,
        InputSignatureContract, MinimumInputRequirements, PrepareCapability, PrepareError,
        PreparedOperation, PreparedOperationBinding, PreparedOperationPlan, ProviderDeviceIdentity,
        ProviderExecutableBinding, ProviderId, ResidentOutputContract, RuntimeInputContract,
        StorageClass,
    };
    use crate::{GraphCompiler, Prepared, Runtime};

    #[derive(Debug)]
    struct DummyPrepared {
        binding: PreparedOperationBinding,
    }

    impl PreparedOperation for DummyPrepared {
        fn binding(&self) -> &PreparedOperationBinding {
            &self.binding
        }

        fn retained_bytes(&self) -> usize {
            0
        }
    }

    #[derive(Debug)]
    struct TestElementwise;

    impl ElementwiseRuntime for TestElementwise {
        fn prepare(
            &self,
            request: ElementwisePrepareRequest<'_>,
        ) -> Result<PrepareCapability, PrepareError> {
            let minimum = MinimumInputRequirements::new()
                .with_dtype()
                .with_rank()
                .with_concrete_dimensions();
            if let Some(wider) = request.context().widen_for(minimum)? {
                return Ok(PrepareCapability::NeedsSpecialization(wider));
            }
            Ok(PrepareCapability::Prepared(
                PreparedOperationPlan::metadata(Arc::new(DummyPrepared {
                    binding: request.context().binding().clone(),
                })),
            ))
        }
    }

    let mut engine = HookEngine::with_inline_light();
    let target = engine.target();
    let mut caps = CoreCapabilityBundle::builder();
    caps.elementwise(Arc::new(TestElementwise));
    let host = StorageClass::new("tenferro.test.host").expect("storage");
    let ingress = InputIngressContract::new(
        InputPlacementContract::new(|_, _| true),
        InputSignatureContract::new(|_, _, _, _| true),
        RuntimeInputContract::new(|_, _| true),
        ResidentOutputContract::new(|_, _| true),
    );
    let registration = EngineRegistration::executable(
        ProviderExecutableBinding::new(
            target.engine_id().clone(),
            HardwareClassId::new("tenferro.cpu.host").expect("hw"),
            vec![host.clone()].into(),
            host,
            ExecutableEngineContract::new(
                ProviderDeviceIdentity::new(
                    ProviderId::new("tenferro.test.inline_light").expect("provider"),
                    "hook:0",
                )
                .expect("device"),
                target.context_identity(),
                caps.build(),
                ingress,
            ),
        )
        .expect("binding"),
    );
    let mut rb = Runtime::builder();
    rb.register_engine(registration).expect("register");
    let rt = rb.build().expect("build runtime");

    let trace = crate::TraceContext::new();
    let inputs: Vec<_> = (0..6)
        .map(|_| {
            trace
                .input_concrete_shape(DType::F64, &[3])
                .expect("trace input")
        })
        .collect();
    let outputs: Vec<_> = inputs.iter().map(|x| x.neg().expect("neg")).collect();
    let g = GraphCompiler::new()
        .compile(
            &outputs.iter().collect::<Vec<_>>(),
            &inputs.iter().collect::<Vec<_>>(),
        )
        .expect("compile");

    let tensors: Vec<_> = (0..6)
        .map(|_| Tensor::from_vec_col_major(vec![3], vec![1.0_f64, -2.0, 3.5]).expect("tensor"))
        .collect();
    let reads: Vec<_> = tensors.iter().map(TensorRead::from_tensor).collect();
    let prepared = rt
        .prepare(&g, &reads, std::slice::from_ref(&target))
        .expect("prepare");

    assert!(!prepared.has_light_program());

    let input_keys_bytes = size_of_val(prepared.program_for_test().input_keys());
    assert!(input_keys_bytes > 0);
    let projection_bytes = specialization_projection_retained_bytes(
        prepared.prepared_for_test().specialization_for_test(),
    )
    .expect("projection bytes");
    assert!(projection_bytes > 0);
    let expected_before_light = size_of::<Prepared>()
        + input_keys_bytes
        + prepared
            .prepared_for_test()
            .owned_retained_bytes()
            .expect("owned bytes")
        + projection_bytes
        + prepared
            .prepared_for_test()
            .root_for_test()
            .logical_retained_bytes_for_test()
            .expect("root bytes")
        + size_of::<InputSignature>()
        + prepared
            .signature_for_test()
            .logical_retained_bytes()
            .expect("signature bytes")
        + size_of_val(prepared.targets())
        + size_of::<OnceLock<Option<LightProgram>>>();
    assert_eq!(prepared.retained_bytes(), expected_before_light);

    let out = rt
        .run_direct(&mut engine, &prepared, &reads)
        .expect("run_direct builds light program");
    assert_eq!(
        out[0]
            .read()
            .as_tensor()
            .expect("owned")
            .as_slice::<f64>()
            .expect("f64"),
        &[-1.0, 2.0, -3.5]
    );
    assert!(prepared.has_light_program());
    // Compute the expected light-program bytes independently from the known
    // 6 rank-1 instructions and HookEngine's heap-backed `Vec<u64>` plan
    // payload (`size_of::<Vec<u64>>() + 16 * size_of::<u64>()` per kernel),
    // without calling `LightProgram::logical_retained_bytes`.
    let op_count = 6usize;
    let plan_shell_bytes = size_of::<Vec<u64>>();
    let plan_heap_bytes = 16 * size_of::<u64>();
    let expected_light_bytes = op_count
        * (size_of::<Option<crate::LightKernel>>()
            + size_of::<crate::runtime::machinery::light::LightEntryKind>()
            + plan_shell_bytes
            + plan_heap_bytes);
    assert_eq!(
        prepared.retained_bytes(),
        expected_before_light + expected_light_bytes
    );

    // Priming the runtime cache with `g` and then preparing a distinct,
    // structurally equal `CompiledGraph` reuses the cached root while retaining
    // the caller's own `SemanticProgram`, so `Prepared::retained_bytes()` must
    // charge both live semantic allocations.
    let trace2 = crate::TraceContext::new();
    let inputs2: Vec<_> = (0..6)
        .map(|_| {
            trace2
                .input_concrete_shape(DType::F64, &[3])
                .expect("trace input")
        })
        .collect();
    let outputs2: Vec<_> = inputs2.iter().map(|x| x.neg().expect("neg")).collect();
    let g2 = GraphCompiler::new()
        .compile(
            &outputs2.iter().collect::<Vec<_>>(),
            &inputs2.iter().collect::<Vec<_>>(),
        )
        .expect("compile");
    assert!(g.program().semantic_eq(g2.program()));
    assert!(!std::ptr::eq(g.program(), g2.program()));

    let prepared_same_arc = rt
        .prepare(&g, &reads, std::slice::from_ref(&target))
        .expect("prepare same Arc");
    assert!(Arc::ptr_eq(
        prepared.prepared_for_test().root_for_test(),
        prepared_same_arc.prepared_for_test().root_for_test(),
    ));
    assert_eq!(prepared_same_arc.retained_bytes(), expected_before_light);

    let prepared_distinct_arc = rt
        .prepare(&g2, &reads, std::slice::from_ref(&target))
        .expect("prepare distinct structurally equal graph");
    assert!(Arc::ptr_eq(
        prepared.prepared_for_test().root_for_test(),
        prepared_distinct_arc.prepared_for_test().root_for_test(),
    ));
    assert!(!std::ptr::eq(
        prepared_distinct_arc.program_for_test().program(),
        prepared_distinct_arc
            .prepared_for_test()
            .root_for_test()
            .semantic()
            .as_ref(),
    ));
    let second_semantic_bytes = g2
        .program()
        .logical_retained_bytes()
        .expect("second semantic bytes");
    assert!(second_semantic_bytes > 0);
    assert_eq!(
        prepared_distinct_arc.retained_bytes(),
        expected_before_light + second_semantic_bytes,
    );
}
