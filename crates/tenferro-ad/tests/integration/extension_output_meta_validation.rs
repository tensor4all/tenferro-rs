//! Eager runtime validation of extension output count, dtype, and shape
//! against `ExtensionOp::infer_output_meta` (issue #3387).

use std::any::Any;
use std::hash::Hasher;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use tenferro_ad::extension::{
    apply_eager, apply_eager_with_targeted_extension_in_session, EagerExtensionTarget, ExtensionOp,
};
use tenferro_ad::semantic_extension::{
    AdValue, ResidualSpec, SemanticAdError, SemanticExtensionRuleSet, SemanticPrimalVjpRequest,
    SemanticPrimalVjpRule,
};
use tenferro_ad::{AdContext, EagerRuntime, Error, ErrorPhase, Tensor};
use tenferro_cpu::CpuEngine;
use tenferro_runtime::extension::{
    ExtensionAliasDeclaration, ExtensionEffectDeclaration, ExtensionShapeContext,
};
use tenferro_runtime::program::{CoreSemanticOp, SemanticProgramBuilder};
use tenferro_runtime::{
    DType, EngineId, ErasedExecutionContext, ExecutionContextIdentity, ExtensionCacheStore,
    ExtensionEngine, ExtensionModule, ExtensionModuleError, ExtensionModuleId,
    ExtensionModuleRegistrar, ExtensionPlanningConfig, ExtensionPrepareRequest, PrepareCapability,
    PrepareError, PreparedOperation, PreparedOperationBinding, PreparedOperationExecutor,
    PreparedOperationPlan, SymDim, TensorRead,
};
use tenferro_tensor::{Engine, ValidationError};

const EAGER_SHAPE_FAMILY: &str = "tenferro-ad-tests.eager-output-shape.v1";
const EAGER_DTYPE_FAMILY: &str = "tenferro-ad-tests.eager-output-dtype.v1";
const EAGER_MULTI_FAMILY: &str = "tenferro-ad-tests.eager-output-multi.v1";
const EAGER_OWNER_FAMILY: &str = "tenferro-ad-tests.eager-output-owner.v1";
const EAGER_VALID_FAMILY: &str = "tenferro-ad-tests.eager-output-valid.v1";

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum EagerShapeDeclared {
    Input1,
    Fixed(Vec<usize>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum EagerShapeKernel {
    AddBroadcast,
    ExpNegInput0,
}

#[derive(Clone, Debug)]
struct EagerShapeMismatchExt {
    declared: EagerShapeDeclared,
    kernel: EagerShapeKernel,
}

impl ExtensionOp for EagerShapeMismatchExt {
    fn family_id(&self) -> &'static str {
        EAGER_SHAPE_FAMILY
    }

    fn payload_hash(&self, mut state: &mut dyn Hasher) {
        use std::hash::Hash;
        self.declared.hash(&mut state);
        self.kernel.hash(&mut state);
    }

    fn payload_eq(&self, other: &dyn ExtensionOp) -> bool {
        other
            .as_any()
            .downcast_ref::<Self>()
            .is_some_and(|rhs| self.declared == rhs.declared && self.kernel == rhs.kernel)
    }

    fn clone_arc(&self) -> Arc<dyn ExtensionOp> {
        Arc::new(self.clone())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn input_count(&self) -> usize {
        2
    }

    fn output_count(&self) -> usize {
        1
    }

    fn semantic_effects(&self) -> ExtensionEffectDeclaration<'_> {
        ExtensionEffectDeclaration::Declared(&[])
    }

    fn semantic_aliases(&self) -> ExtensionAliasDeclaration<'_> {
        ExtensionAliasDeclaration::AllFresh
    }

    fn infer_output_meta(
        &self,
        ctx: &mut ExtensionShapeContext<'_>,
    ) -> tenferro_tensor::Result<Vec<(DType, Vec<SymDim>)>> {
        let shape = match &self.declared {
            EagerShapeDeclared::Input1 => ctx.input_shape(1)?.to_vec(),
            EagerShapeDeclared::Fixed(dims) => dims.iter().copied().map(SymDim::from).collect(),
        };
        Ok(vec![(ctx.input_dtype(0)?, shape)])
    }
}

#[derive(Clone, Debug)]
struct EagerDtypeMismatchExt;

impl ExtensionOp for EagerDtypeMismatchExt {
    fn family_id(&self) -> &'static str {
        EAGER_DTYPE_FAMILY
    }

    fn payload_hash(&self, state: &mut dyn Hasher) {
        state.write_u8(1);
    }

    fn payload_eq(&self, other: &dyn ExtensionOp) -> bool {
        other.as_any().is::<Self>()
    }

    fn clone_arc(&self) -> Arc<dyn ExtensionOp> {
        Arc::new(self.clone())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn input_count(&self) -> usize {
        1
    }

    fn output_count(&self) -> usize {
        1
    }

    fn semantic_effects(&self) -> ExtensionEffectDeclaration<'_> {
        ExtensionEffectDeclaration::Declared(&[])
    }

    fn semantic_aliases(&self) -> ExtensionAliasDeclaration<'_> {
        ExtensionAliasDeclaration::AllFresh
    }

    fn infer_output_meta(
        &self,
        ctx: &mut ExtensionShapeContext<'_>,
    ) -> tenferro_tensor::Result<Vec<(DType, Vec<SymDim>)>> {
        Ok(vec![(DType::F32, ctx.input_shape(0)?.to_vec())])
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum EagerMultiBehavior {
    Valid,
    WrongOutput1DType,
    WrongOutput1Shape,
}

#[derive(Clone, Debug)]
struct EagerMultiOutExt {
    behavior: EagerMultiBehavior,
}

impl ExtensionOp for EagerMultiOutExt {
    fn family_id(&self) -> &'static str {
        EAGER_MULTI_FAMILY
    }

    fn payload_hash(&self, mut state: &mut dyn Hasher) {
        use std::hash::Hash;
        self.behavior.hash(&mut state);
    }

    fn payload_eq(&self, other: &dyn ExtensionOp) -> bool {
        other
            .as_any()
            .downcast_ref::<Self>()
            .is_some_and(|rhs| self.behavior == rhs.behavior)
    }

    fn clone_arc(&self) -> Arc<dyn ExtensionOp> {
        Arc::new(self.clone())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn input_count(&self) -> usize {
        1
    }

    fn output_count(&self) -> usize {
        2
    }

    fn semantic_effects(&self) -> ExtensionEffectDeclaration<'_> {
        ExtensionEffectDeclaration::Declared(&[])
    }

    fn semantic_aliases(&self) -> ExtensionAliasDeclaration<'_> {
        ExtensionAliasDeclaration::AllFresh
    }

    fn infer_output_meta(
        &self,
        ctx: &mut ExtensionShapeContext<'_>,
    ) -> tenferro_tensor::Result<Vec<(DType, Vec<SymDim>)>> {
        let shape = ctx.input_shape(0)?.to_vec();
        Ok(vec![(DType::F64, shape.clone()), (DType::I64, shape)])
    }
}

#[derive(Clone, Debug)]
struct EagerOwnerFallbackExt;

impl ExtensionOp for EagerOwnerFallbackExt {
    fn family_id(&self) -> &'static str {
        EAGER_OWNER_FAMILY
    }

    fn payload_hash(&self, state: &mut dyn Hasher) {
        state.write_u8(2);
    }

    fn payload_eq(&self, other: &dyn ExtensionOp) -> bool {
        other.as_any().is::<Self>()
    }

    fn clone_arc(&self) -> Arc<dyn ExtensionOp> {
        Arc::new(self.clone())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn input_count(&self) -> usize {
        1
    }

    fn output_count(&self) -> usize {
        1
    }

    fn semantic_effects(&self) -> ExtensionEffectDeclaration<'_> {
        ExtensionEffectDeclaration::Declared(&[])
    }

    fn semantic_aliases(&self) -> ExtensionAliasDeclaration<'_> {
        ExtensionAliasDeclaration::AllFresh
    }

    fn infer_output_meta(
        &self,
        _ctx: &mut ExtensionShapeContext<'_>,
    ) -> tenferro_tensor::Result<Vec<(DType, Vec<SymDim>)>> {
        Ok(vec![(DType::F64, vec![SymDim::from(2), SymDim::from(2)])])
    }
}

/// Valid unary `y = x * x` extension with a registered VJP rule `dx = 2 * ct * x`.
#[derive(Clone, Debug)]
struct EagerValidSquareExt;

impl ExtensionOp for EagerValidSquareExt {
    fn family_id(&self) -> &'static str {
        EAGER_VALID_FAMILY
    }

    fn payload_hash(&self, state: &mut dyn Hasher) {
        state.write_u8(3);
    }

    fn payload_eq(&self, other: &dyn ExtensionOp) -> bool {
        other.as_any().is::<Self>()
    }

    fn clone_arc(&self) -> Arc<dyn ExtensionOp> {
        Arc::new(self.clone())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn input_count(&self) -> usize {
        1
    }

    fn output_count(&self) -> usize {
        1
    }

    fn semantic_effects(&self) -> ExtensionEffectDeclaration<'_> {
        ExtensionEffectDeclaration::Declared(&[])
    }

    fn semantic_aliases(&self) -> ExtensionAliasDeclaration<'_> {
        ExtensionAliasDeclaration::AllFresh
    }

    fn infer_output_meta(
        &self,
        ctx: &mut ExtensionShapeContext<'_>,
    ) -> tenferro_tensor::Result<Vec<(DType, Vec<SymDim>)>> {
        Ok(vec![(ctx.input_dtype(0)?, ctx.input_shape(0)?.to_vec())])
    }
}

#[derive(Debug)]
struct SquareRule;

impl SemanticPrimalVjpRule for SquareRule {
    fn family_id(&self) -> &'static str {
        EAGER_VALID_FAMILY
    }

    fn residual_mask(&self) -> ResidualSpec {
        ResidualSpec::input(0)
    }

    fn primal_vjp(
        &self,
        request: SemanticPrimalVjpRequest<'_>,
        builder: &mut SemanticProgramBuilder,
    ) -> Result<Box<[AdValue]>, SemanticAdError> {
        let AdValue::Value(cotangent) = request.cotangent_outputs()[0] else {
            return Ok(vec![AdValue::Absent].into_boxed_slice());
        };
        let x = request.primal_input_value(0)?;
        let prod = builder.add_op(CoreSemanticOp::Mul, &[cotangent, x])?[0];
        let dx = builder.add_op(CoreSemanticOp::Add, &[prod, prod])?[0];
        Ok(vec![AdValue::Value(dx)].into_boxed_slice())
    }
}

#[derive(Debug)]
struct EagerTestConfig(&'static str);

impl ExtensionPlanningConfig for EagerTestConfig {
    fn family_id(&self) -> &'static str {
        self.0
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn payload_hash(&self, state: &mut dyn Hasher) {
        state.write(self.0.as_bytes());
    }

    fn payload_eq(&self, other: &dyn ExtensionPlanningConfig) -> bool {
        other
            .as_any()
            .downcast_ref::<Self>()
            .is_some_and(|rhs| self.0 == rhs.0)
    }

    fn retained_bytes(&self) -> usize {
        0
    }
}

#[derive(Debug)]
struct EagerTestPrepared {
    binding: PreparedOperationBinding,
}

impl PreparedOperation for EagerTestPrepared {
    fn binding(&self) -> &PreparedOperationBinding {
        &self.binding
    }

    fn retained_bytes(&self) -> usize {
        0
    }
}

#[derive(Debug)]
enum EagerTestExecutor {
    Shape(EagerShapeKernel),
    Dtype,
    Multi(EagerMultiBehavior),
    OwnerFallback,
    ValidSquare,
}

impl EagerTestExecutor {
    fn eval(
        &self,
        engine: &mut dyn Engine,
        inputs: &[TensorRead<'_>],
    ) -> tenferro_runtime::Result<Vec<Tensor>> {
        match self {
            Self::Shape(kernel) => {
                let out = match kernel {
                    EagerShapeKernel::AddBroadcast => {
                        let rhs = if inputs[1].shape().is_empty() {
                            inputs[1]
                                .clone()
                                .broadcast_in_dim_view(inputs[0].shape(), &[])?
                        } else {
                            inputs[1].clone()
                        };
                        engine.add_read(inputs[0].clone(), rhs)?
                    }
                    EagerShapeKernel::ExpNegInput0 => {
                        let neg = engine.neg_read(inputs[0].clone())?;
                        engine.exp_read(TensorRead::from_tensor(&neg))?
                    }
                };
                Ok(vec![out])
            }
            Self::Dtype => Ok(vec![engine.exp_read(inputs[0].clone())?]),
            Self::Multi(behavior) => {
                let len = inputs[0].shape().iter().product::<usize>();
                let out0 = engine.neg_read(inputs[0].clone())?;
                match behavior {
                    EagerMultiBehavior::Valid => {
                        let out1 = Tensor::from_vec_col_major(
                            inputs[0].shape().to_vec(),
                            (0..len as i64).collect(),
                        )?;
                        Ok(vec![out0, out1])
                    }
                    EagerMultiBehavior::WrongOutput1DType => {
                        let out1 = engine.exp_read(inputs[0].clone())?;
                        Ok(vec![out0, out1])
                    }
                    EagerMultiBehavior::WrongOutput1Shape => {
                        let bad_len = len.saturating_sub(1).max(1);
                        let bad_len = if bad_len == len { len + 1 } else { bad_len };
                        let out1 = Tensor::from_vec_col_major(
                            vec![bad_len],
                            (0..bad_len as i64).collect(),
                        )?;
                        Ok(vec![out0, out1])
                    }
                }
            }
            Self::OwnerFallback => Ok(vec![engine.neg_read(inputs[0].clone())?]),
            Self::ValidSquare => Ok(vec![engine.mul_read(inputs[0].clone(), inputs[0].clone())?]),
        }
    }
}

impl PreparedOperationExecutor for EagerTestExecutor {
    fn execute(
        &self,
        context: &mut ErasedExecutionContext<'_>,
        _extension_caches: &mut ExtensionCacheStore,
        inputs: &[TensorRead<'_>],
    ) -> tenferro_runtime::Result<Vec<Tensor>> {
        let engine = context
            .downcast_mut::<CpuEngine>(ExecutionContextIdentity::of::<CpuEngine>())
            .map_err(|source| {
                Error::runtime_state_source("eager-meta-test", ErrorPhase::Execution, source)
            })?;
        self.eval(engine, inputs)
    }

    fn supports_borrowed_engine(&self) -> bool {
        !matches!(self, Self::OwnerFallback)
    }

    fn execute_on_borrowed_engine(
        &self,
        session: &mut dyn Engine,
        _extension_caches: &mut ExtensionCacheStore,
        inputs: &[TensorRead<'_>],
    ) -> tenferro_runtime::Result<Vec<Tensor>> {
        self.eval(session, inputs)
    }
}

#[derive(Debug)]
struct EagerTestEngine {
    family_id: &'static str,
    engine_id: EngineId,
    prepare_calls: Arc<AtomicUsize>,
}

impl ExtensionEngine for EagerTestEngine {
    fn family_id(&self) -> &'static str {
        self.family_id
    }

    fn engine_id(&self) -> &EngineId {
        &self.engine_id
    }

    fn context_identity(&self) -> ExecutionContextIdentity {
        ExecutionContextIdentity::of::<CpuEngine>()
    }

    fn prepare(
        &self,
        request: ExtensionPrepareRequest<'_>,
    ) -> Result<PrepareCapability, PrepareError> {
        self.prepare_calls.fetch_add(1, Ordering::SeqCst);
        let executor = if let Some(op) = request
            .operation()
            .as_any()
            .downcast_ref::<EagerShapeMismatchExt>()
        {
            EagerTestExecutor::Shape(op.kernel)
        } else if request.operation().as_any().is::<EagerDtypeMismatchExt>() {
            EagerTestExecutor::Dtype
        } else if let Some(op) = request
            .operation()
            .as_any()
            .downcast_ref::<EagerMultiOutExt>()
        {
            EagerTestExecutor::Multi(op.behavior)
        } else if request.operation().as_any().is::<EagerOwnerFallbackExt>() {
            EagerTestExecutor::OwnerFallback
        } else if request.operation().as_any().is::<EagerValidSquareExt>() {
            EagerTestExecutor::ValidSquare
        } else {
            return Ok(PrepareCapability::Unsupported(
                tenferro_runtime::UnsupportedReason::Operation {
                    operation: request.operation().family_id(),
                },
            ));
        };
        Ok(PrepareCapability::Prepared(
            PreparedOperationPlan::executable(
                Arc::new(EagerTestPrepared {
                    binding: request.binding().clone(),
                }),
                Arc::new(executor),
            ),
        ))
    }
}

#[derive(Debug)]
struct EagerTestModule {
    module_id: ExtensionModuleId,
    family_id: &'static str,
    engine_id: EngineId,
    prepare_calls: Arc<AtomicUsize>,
}

impl ExtensionModule for EagerTestModule {
    fn module_id(&self) -> &ExtensionModuleId {
        &self.module_id
    }

    fn configure(
        &self,
        registrar: &mut ExtensionModuleRegistrar<'_>,
    ) -> Result<(), ExtensionModuleError> {
        registrar.register_engine(Arc::new(EagerTestEngine {
            family_id: self.family_id,
            engine_id: self.engine_id.clone(),
            prepare_calls: Arc::clone(&self.prepare_calls),
        }))?;
        registrar.register_planning_config(
            self.engine_id.clone(),
            Arc::new(EagerTestConfig(self.family_id)),
        )
    }
}

fn module_for(
    suffix: &str,
    family_id: &'static str,
    engine_id: EngineId,
    prepare_calls: Arc<AtomicUsize>,
) -> Arc<dyn ExtensionModule> {
    Arc::new(EagerTestModule {
        module_id: ExtensionModuleId::new(format!("tenferro-ad-tests.eager-meta-{suffix}.v1"))
            .unwrap(),
        family_id,
        engine_id,
        prepare_calls,
    })
}

fn assert_eager_output_validation_error(
    error: Error,
    family_id: &str,
    expected_substrings: &[&str],
    context: &str,
) {
    assert!(
        matches!(
            &error,
            Error::Validation {
                op: "extension",
                phase: ErrorPhase::Execution,
                source: ValidationError::InvalidArgument {
                    argument: "outputs",
                    ..
                },
            }
        ),
        "{context}: expected eager Error::Validation(Execution, InvalidArgument(outputs)), got {error:?}"
    );
    let rendered = error.to_string();
    assert!(
        rendered.contains(family_id),
        "{context}: eager error {rendered:?} must name family_id {family_id:?}"
    );
    for needle in expected_substrings {
        assert!(
            rendered.contains(needle),
            "{context}: eager error {rendered:?} must contain {needle:?}"
        );
    }
}

fn f64_tensor(shape: &[usize]) -> Tensor {
    let len = shape.iter().product::<usize>();
    let values = (0..len).map(|i| 0.5 + (i as f64) * 0.25).collect();
    Tensor::from_vec_col_major(shape.to_vec(), values).unwrap()
}

fn build_eager_runtime() -> (Arc<EagerRuntime>, Arc<AtomicUsize>) {
    let rules = SemanticExtensionRuleSet::new()
        .with_primal_vjp(Arc::new(SquareRule))
        .unwrap();
    let ad = AdContext::builder()
        .with_semantic_extension_rules(rules)
        .unwrap()
        .build()
        .unwrap();
    let runtime = EagerRuntime::with_ad_context(&ad).unwrap();
    let prepare_calls = Arc::new(AtomicUsize::new(0));
    let engine_id = tenferro_cpu::runtime_engine_id().unwrap();
    for (suffix, family_id) in [
        ("shape", EAGER_SHAPE_FAMILY),
        ("dtype", EAGER_DTYPE_FAMILY),
        ("multi", EAGER_MULTI_FAMILY),
        ("owner", EAGER_OWNER_FAMILY),
        ("valid", EAGER_VALID_FAMILY),
    ] {
        runtime
            .install_extension_module(module_for(
                suffix,
                family_id,
                engine_id.clone(),
                Arc::clone(&prepare_calls),
            ))
            .unwrap();
    }
    (runtime, prepare_calls)
}

struct EagerShapeCase {
    label: &'static str,
    x_shape: &'static [usize],
    y_shape: &'static [usize],
    declared: EagerShapeDeclared,
    kernel: EagerShapeKernel,
    expected_str: &'static str,
    actual_str: &'static str,
}

#[test]
fn apply_eager_rejects_mismatched_shapes_on_cache_miss_and_cache_hit() {
    let (runtime, prepare_calls) = build_eager_runtime();
    let mut engine = CpuEngine::serial();

    let cases = [
        EagerShapeCase {
            label: "eager_row1_vec4_scalar",
            x_shape: &[4],
            y_shape: &[],
            declared: EagerShapeDeclared::Input1,
            kernel: EagerShapeKernel::AddBroadcast,
            expected_str: "[]",
            actual_str: "[4]",
        },
        EagerShapeCase {
            label: "eager_row2_vec4_vec3",
            x_shape: &[4],
            y_shape: &[3],
            declared: EagerShapeDeclared::Input1,
            kernel: EagerShapeKernel::ExpNegInput0,
            expected_str: "[3]",
            actual_str: "[4]",
        },
        EagerShapeCase {
            label: "eager_row3_mat2x2_vec4",
            x_shape: &[2, 2],
            y_shape: &[4],
            declared: EagerShapeDeclared::Input1,
            kernel: EagerShapeKernel::ExpNegInput0,
            expected_str: "[4]",
            actual_str: "[2, 2]",
        },
        EagerShapeCase {
            label: "eager_row4_matching4_declared_2x2",
            x_shape: &[4],
            y_shape: &[4],
            declared: EagerShapeDeclared::Fixed(vec![2, 2]),
            kernel: EagerShapeKernel::ExpNegInput0,
            expected_str: "[2, 2]",
            actual_str: "[4]",
        },
    ];

    for case in cases {
        let op: Arc<dyn ExtensionOp> = Arc::new(EagerShapeMismatchExt {
            declared: case.declared,
            kernel: case.kernel,
        });
        for tracked in [false, true] {
            runtime.clear_caches().unwrap();
            let x = if tracked {
                runtime.variable_from(f64_tensor(case.x_shape)).unwrap()
            } else {
                runtime.constant_from(f64_tensor(case.x_shape)).unwrap()
            };
            let y = runtime.constant_from(f64_tensor(case.y_shape)).unwrap();

            // Call 1: cache miss.
            let before_miss = prepare_calls.load(Ordering::SeqCst);
            let miss_err = apply_eager(&mut engine, Arc::clone(&op), &[&x, &y])
                .expect_err("eager cache-miss shape mismatch must fail");
            assert_eq!(
                prepare_calls.load(Ordering::SeqCst),
                before_miss + 1,
                "{} (tracked={tracked}): first call must be a cache miss",
                case.label
            );
            assert_eager_output_validation_error(
                miss_err,
                EAGER_SHAPE_FAMILY,
                &["output 0", case.expected_str, case.actual_str],
                &format!("{}_miss_tracked_{tracked}", case.label),
            );

            // Call 2: cache hit must still fail with the same typed error.
            let before_hit = prepare_calls.load(Ordering::SeqCst);
            let hit_err = apply_eager(&mut engine, Arc::clone(&op), &[&x, &y])
                .expect_err("eager cache-hit shape mismatch must still fail");
            assert_eq!(
                prepare_calls.load(Ordering::SeqCst),
                before_hit,
                "{} (tracked={tracked}): second call must hit the immediate extension cache",
                case.label
            );
            assert_eager_output_validation_error(
                hit_err,
                EAGER_SHAPE_FAMILY,
                &["output 0", case.expected_str, case.actual_str],
                &format!("{}_hit_tracked_{tracked}", case.label),
            );
        }
    }

    // Tracked error calls must not corrupt AD state for subsequent valid calls.
    let x = runtime
        .variable_from(Tensor::from_vec_col_major(vec![3], vec![1.0_f64, 2.0, 3.0]).unwrap())
        .unwrap();
    let y = apply_eager(&mut engine, Arc::new(EagerValidSquareExt), &[&x])
        .unwrap()
        .remove(0);
    let dx_tensor = runtime
        .with_eager_session(&mut engine, |session| {
            let loss = session.reduce_sum(&y, None)?;
            session.grad(&loss, &x)
        })
        .unwrap();
    let dx = dx_tensor.value().unwrap();
    assert_eq!(dx.as_slice::<f64>().unwrap(), &[2.0, 4.0, 6.0]);
}

#[test]
fn apply_eager_rejects_wrong_dtype_multi_output_and_owner_fallback_mismatches() {
    let (runtime, prepare_calls) = build_eager_runtime();
    let mut engine = CpuEngine::serial();
    let x = runtime.variable_from(f64_tensor(&[4])).unwrap();

    // Wrong dtype on cache miss and cache hit.
    let dtype_op: Arc<dyn ExtensionOp> = Arc::new(EagerDtypeMismatchExt);
    let before = prepare_calls.load(Ordering::SeqCst);
    let err_miss = apply_eager(&mut engine, Arc::clone(&dtype_op), &[&x])
        .expect_err("eager wrong output dtype must fail on cache miss");
    assert_eq!(prepare_calls.load(Ordering::SeqCst), before + 1);
    assert_eager_output_validation_error(
        err_miss,
        EAGER_DTYPE_FAMILY,
        &["output 0", "F32", "F64"],
        "eager_dtype_miss",
    );
    let err_hit = apply_eager(&mut engine, Arc::clone(&dtype_op), &[&x])
        .expect_err("eager wrong output dtype must fail on cache hit");
    assert_eq!(prepare_calls.load(Ordering::SeqCst), before + 1);
    assert_eager_output_validation_error(
        err_hit,
        EAGER_DTYPE_FAMILY,
        &["output 0", "F32", "F64"],
        "eager_dtype_hit",
    );

    // Multi-output mixed dtype: output 1 wrong dtype and wrong shape.
    let err_multi_dtype = apply_eager(
        &mut engine,
        Arc::new(EagerMultiOutExt {
            behavior: EagerMultiBehavior::WrongOutput1DType,
        }),
        &[&x],
    )
    .expect_err("eager multi-output wrong output 1 dtype must fail");
    assert_eager_output_validation_error(
        err_multi_dtype,
        EAGER_MULTI_FAMILY,
        &["output 1", "I64", "F64"],
        "eager_multi_wrong_dtype",
    );

    let err_multi_shape = apply_eager(
        &mut engine,
        Arc::new(EagerMultiOutExt {
            behavior: EagerMultiBehavior::WrongOutput1Shape,
        }),
        &[&x],
    )
    .expect_err("eager multi-output wrong output 1 shape must fail");
    assert_eager_output_validation_error(
        err_multi_shape,
        EAGER_MULTI_FAMILY,
        &["output 1", "[4]", "[3]"],
        "eager_multi_wrong_shape",
    );

    // Valid multi-output mixed dtype succeeds.
    let valid_multi = apply_eager(
        &mut engine,
        Arc::new(EagerMultiOutExt {
            behavior: EagerMultiBehavior::Valid,
        }),
        &[&x],
    )
    .unwrap();
    assert_eq!(valid_multi.len(), 2);
    assert_eq!(valid_multi[0].dtype(), DType::F64);
    assert_eq!(valid_multi[1].dtype(), DType::I64);
    assert_eq!(
        valid_multi[1].value().unwrap().as_slice::<i64>().unwrap(),
        &[0, 1, 2, 3]
    );

    // Owner-fallback executor (`supports_borrowed_engine() == false`) on miss and hit.
    let owner_op: Arc<dyn ExtensionOp> = Arc::new(EagerOwnerFallbackExt);
    let before_owner = prepare_calls.load(Ordering::SeqCst);
    let owner_miss = apply_eager(&mut engine, Arc::clone(&owner_op), &[&x])
        .expect_err("eager owner-fallback wrong shape must fail on cache miss");
    assert_eq!(prepare_calls.load(Ordering::SeqCst), before_owner + 1);
    assert_eager_output_validation_error(
        owner_miss,
        EAGER_OWNER_FAMILY,
        &["output 0", "[2, 2]", "[4]"],
        "eager_owner_fallback_miss",
    );
    let owner_hit = apply_eager(&mut engine, Arc::clone(&owner_op), &[&x])
        .expect_err("eager owner-fallback wrong shape must fail on cache hit");
    assert_eq!(prepare_calls.load(Ordering::SeqCst), before_owner + 1);
    assert_eager_output_validation_error(
        owner_hit,
        EAGER_OWNER_FAMILY,
        &["output 0", "[2, 2]", "[4]"],
        "eager_owner_fallback_hit",
    );
}

#[test]
fn apply_eager_with_targeted_extension_in_session_rejects_wrong_shape_and_dtype() {
    let runtime = EagerRuntime::new().unwrap();
    let mut engine = CpuEngine::serial();
    let prepare_calls = Arc::new(AtomicUsize::new(0));

    let x = runtime.variable_from(f64_tensor(&[4])).unwrap();
    let y = runtime.constant_from(f64_tensor(&[3])).unwrap();

    // Shape mismatch through targeted session path (cache miss then cache hit).
    let shape_op: Arc<dyn ExtensionOp> = Arc::new(EagerShapeMismatchExt {
        declared: EagerShapeDeclared::Input1,
        kernel: EagerShapeKernel::ExpNegInput0,
    });
    let err_miss = runtime
        .with_eager_session(&mut engine, |session| {
            apply_eager_with_targeted_extension_in_session(
                session,
                Arc::clone(&shape_op),
                &[&x, &y],
                |target: EagerExtensionTarget| {
                    Ok(module_for(
                        "session-shape",
                        EAGER_SHAPE_FAMILY,
                        target.engine_id().clone(),
                        Arc::clone(&prepare_calls),
                    ))
                },
            )
        })
        .expect_err("targeted session shape mismatch must fail on cache miss");
    assert_eq!(prepare_calls.load(Ordering::SeqCst), 1);
    assert_eager_output_validation_error(
        err_miss,
        EAGER_SHAPE_FAMILY,
        &["output 0", "[3]", "[4]"],
        "targeted_session_shape_miss",
    );

    let err_hit = runtime
        .with_eager_session(&mut engine, |session| {
            apply_eager_with_targeted_extension_in_session(
                session,
                Arc::clone(&shape_op),
                &[&x, &y],
                |target: EagerExtensionTarget| {
                    Ok(module_for(
                        "session-shape",
                        EAGER_SHAPE_FAMILY,
                        target.engine_id().clone(),
                        Arc::clone(&prepare_calls),
                    ))
                },
            )
        })
        .expect_err("targeted session shape mismatch must fail on cache hit");
    assert_eq!(prepare_calls.load(Ordering::SeqCst), 1);
    assert_eager_output_validation_error(
        err_hit,
        EAGER_SHAPE_FAMILY,
        &["output 0", "[3]", "[4]"],
        "targeted_session_shape_hit",
    );

    // Dtype mismatch through targeted session path.
    let err_dtype = runtime
        .with_eager_session(&mut engine, |session| {
            apply_eager_with_targeted_extension_in_session(
                session,
                Arc::new(EagerDtypeMismatchExt),
                &[&x],
                |target: EagerExtensionTarget| {
                    Ok(module_for(
                        "session-dtype",
                        EAGER_DTYPE_FAMILY,
                        target.engine_id().clone(),
                        Arc::clone(&prepare_calls),
                    ))
                },
            )
        })
        .expect_err("targeted session dtype mismatch must fail");
    assert_eager_output_validation_error(
        err_dtype,
        EAGER_DTYPE_FAMILY,
        &["output 0", "F32", "F64"],
        "targeted_session_dtype",
    );
}
