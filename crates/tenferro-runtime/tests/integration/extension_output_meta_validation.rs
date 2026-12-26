//! Runtime validation of extension output count, dtype, and shape against
//! `ExtensionOp::infer_output_meta` (issue #3387).

use std::any::Any;
use std::hash::Hasher;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use tenferro_cpu::CpuEngine;
use tenferro_runtime::extension::{
    apply, execute_fusible_body, ExtensionAliasDeclaration, ExtensionEffectDeclaration,
    ExtensionOp, ExtensionShapeContext, FusibleBody, FusibleOp,
};
use tenferro_runtime::{
    CompiledGraph, DType, EngineId, ErasedExecutionContext, Error, ErrorPhase,
    ExecutionContextIdentity, ExecutionEngine, ExtensionCacheStore, ExtensionEngine,
    ExtensionModule, ExtensionModuleId, ExtensionModuleRegistrar, ExtensionPlanningConfig,
    ExtensionPrepareRequest, GraphCompiler, PrepareCapability, PrepareError, PreparedOperation,
    PreparedOperationBinding, PreparedOperationExecutor, PreparedOperationPlan, Runtime, SymDim,
    Tensor, TensorRead, TraceContext, TracedTensor,
};
use tenferro_tensor::{Engine, ValidationError};

const SHAPE_MISMATCH_FAMILY: &str = "tenferro-tests.output-shape-mismatch.v1";
const DTYPE_MISMATCH_FAMILY: &str = "tenferro-tests.output-dtype-mismatch.v1";
const MULTI_OUT_FAMILY: &str = "tenferro-tests.output-multi-meta.v1";
const OWNER_FALLBACK_FAMILY: &str = "tenferro-tests.output-owner-fallback.v1";
const VALID_FUSIBLE_FAMILY: &str = "tenferro-tests.output-valid-fusible.v1";

/// Above the CPU fused executor's 16 Ki-element floor, so eligible regions fuse.
const FUSED_LEN: usize = 32 * 1024;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum DeclaredShapeMode {
    /// Declare output shape equal to input 1's shape.
    Input1,
    /// Declare a fixed concrete output shape.
    Fixed(Vec<usize>),
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum KernelShapeBehavior {
    /// Return `x + y` (broadcasting a scalar `y` to `x`'s shape).
    AddBroadcast,
    /// Return `exp(-x)` (preserving `x`'s shape).
    ExpNegInput0,
}

#[derive(Clone, Debug)]
struct ShapeMismatchExt {
    declared: DeclaredShapeMode,
    kernel: KernelShapeBehavior,
    expose_fusible_body: bool,
}

impl ExtensionOp for ShapeMismatchExt {
    fn family_id(&self) -> &'static str {
        SHAPE_MISMATCH_FAMILY
    }

    fn payload_hash(&self, mut state: &mut dyn Hasher) {
        use std::hash::Hash;
        self.declared.hash(&mut state);
        self.kernel.hash(&mut state);
        self.expose_fusible_body.hash(&mut state);
    }

    fn payload_eq(&self, other: &dyn ExtensionOp) -> bool {
        other.as_any().downcast_ref::<Self>().is_some_and(|rhs| {
            self.declared == rhs.declared
                && self.kernel == rhs.kernel
                && self.expose_fusible_body == rhs.expose_fusible_body
        })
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
            DeclaredShapeMode::Input1 => ctx.input_shape(1)?.to_vec(),
            DeclaredShapeMode::Fixed(dims) => dims.iter().copied().map(SymDim::from).collect(),
        };
        Ok(vec![(ctx.input_dtype(0)?, shape)])
    }

    fn fusible_elementwise_body(&self, dtype: DType) -> Option<FusibleBody> {
        if !self.expose_fusible_body || dtype != DType::F64 {
            return None;
        }
        let mut builder = FusibleBody::builder(dtype, 2);
        let lhs = builder.input(0).ok()?;
        let rhs = builder.input(1).ok()?;
        let out = match self.kernel {
            KernelShapeBehavior::AddBroadcast => builder.apply(FusibleOp::Add, &[lhs, rhs]).ok()?,
            KernelShapeBehavior::ExpNegInput0 => {
                let neg = builder.apply(FusibleOp::Negate, &[lhs]).ok()?;
                builder.apply(FusibleOp::Exp, &[neg]).ok()?
            }
        };
        builder.finish(&[out]).ok()
    }
}

#[derive(Clone, Debug)]
struct DtypeMismatchExt {
    declared_dtype: DType,
    expose_fusible_body: bool,
}

impl ExtensionOp for DtypeMismatchExt {
    fn family_id(&self) -> &'static str {
        DTYPE_MISMATCH_FAMILY
    }

    fn payload_hash(&self, mut state: &mut dyn Hasher) {
        use std::hash::Hash;
        self.declared_dtype.hash(&mut state);
        self.expose_fusible_body.hash(&mut state);
    }

    fn payload_eq(&self, other: &dyn ExtensionOp) -> bool {
        other.as_any().downcast_ref::<Self>().is_some_and(|rhs| {
            self.declared_dtype == rhs.declared_dtype
                && self.expose_fusible_body == rhs.expose_fusible_body
        })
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
        Ok(vec![(self.declared_dtype, ctx.input_shape(0)?.to_vec())])
    }

    fn fusible_elementwise_body(&self, dtype: DType) -> Option<FusibleBody> {
        if !self.expose_fusible_body || dtype != self.declared_dtype {
            return None;
        }
        let mut builder = FusibleBody::builder(dtype, 1);
        let x = builder.input(0).ok()?;
        let out = builder.apply(FusibleOp::Exp, &[x]).ok()?;
        builder.finish(&[out]).ok()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum MultiOutBehavior {
    Valid,
    WrongOutput1DType,
    WrongOutput1Shape,
    WrongOutputCount,
}

#[derive(Clone, Debug)]
struct MultiOutExt {
    behavior: MultiOutBehavior,
}

impl ExtensionOp for MultiOutExt {
    fn family_id(&self) -> &'static str {
        MULTI_OUT_FAMILY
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

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum OwnerFallbackBehavior {
    WrongShape,
    WrongDType,
}

#[derive(Clone, Debug)]
struct OwnerFallbackExt {
    behavior: OwnerFallbackBehavior,
}

impl ExtensionOp for OwnerFallbackExt {
    fn family_id(&self) -> &'static str {
        OWNER_FALLBACK_FAMILY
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
        match self.behavior {
            OwnerFallbackBehavior::WrongShape => {
                Ok(vec![(DType::F64, vec![SymDim::from(2), SymDim::from(2)])])
            }
            OwnerFallbackBehavior::WrongDType => {
                Ok(vec![(DType::F32, ctx.input_shape(0)?.to_vec())])
            }
        }
    }
}

#[derive(Clone, Debug)]
struct ValidFusibleExt;

impl ExtensionOp for ValidFusibleExt {
    fn family_id(&self) -> &'static str {
        VALID_FUSIBLE_FAMILY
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
        Ok(vec![(ctx.input_dtype(0)?, ctx.input_shape(0)?.to_vec())])
    }

    fn fusible_elementwise_body(&self, dtype: DType) -> Option<FusibleBody> {
        if dtype != DType::F64 {
            return None;
        }
        let mut builder = FusibleBody::builder(dtype, 1);
        let x = builder.input(0).ok()?;
        let t = builder.apply(FusibleOp::Tanh, &[x]).ok()?;
        let out = builder.apply(FusibleOp::Exp, &[t]).ok()?;
        builder.finish(&[out]).ok()
    }
}

#[derive(Debug)]
struct TestConfig(&'static str);

impl ExtensionPlanningConfig for TestConfig {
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
struct TestPreparedOp {
    binding: PreparedOperationBinding,
}

impl PreparedOperation for TestPreparedOp {
    fn binding(&self) -> &PreparedOperationBinding {
        &self.binding
    }

    fn retained_bytes(&self) -> usize {
        0
    }
}

#[derive(Debug)]
enum TestExecutor {
    ShapeMismatch {
        kernel: KernelShapeBehavior,
        calls: Arc<AtomicUsize>,
    },
    DtypeMismatch {
        calls: Arc<AtomicUsize>,
    },
    MultiOut {
        behavior: MultiOutBehavior,
    },
    OwnerFallback,
    ValidFusible {
        calls: Arc<AtomicUsize>,
    },
}

impl TestExecutor {
    fn run_on_engine(
        &self,
        engine: &mut dyn Engine,
        inputs: &[TensorRead<'_>],
    ) -> tenferro_runtime::Result<Vec<Tensor>> {
        match self {
            Self::ShapeMismatch { kernel, calls } => {
                calls.fetch_add(1, Ordering::SeqCst);
                let out = match kernel {
                    KernelShapeBehavior::AddBroadcast => {
                        let rhs = if inputs[1].shape().is_empty() {
                            inputs[1]
                                .clone()
                                .broadcast_in_dim_view(inputs[0].shape(), &[])?
                        } else {
                            inputs[1].clone()
                        };
                        engine.add_read(inputs[0].clone(), rhs)?
                    }
                    KernelShapeBehavior::ExpNegInput0 => {
                        let neg = engine.neg_read(inputs[0].clone())?;
                        engine.exp_read(TensorRead::from_tensor(&neg))?
                    }
                };
                Ok(vec![out])
            }
            Self::DtypeMismatch { calls } => {
                calls.fetch_add(1, Ordering::SeqCst);
                let out = engine.exp_read(inputs[0].clone())?;
                Ok(vec![out])
            }
            Self::MultiOut { behavior } => {
                let len = inputs[0].shape().iter().product::<usize>();
                let out0 = engine.neg_read(inputs[0].clone())?;
                match behavior {
                    MultiOutBehavior::Valid => {
                        let out1 = Tensor::from_vec_col_major(
                            inputs[0].shape().to_vec(),
                            (0..len as i64).collect(),
                        )?;
                        Ok(vec![out0, out1])
                    }
                    MultiOutBehavior::WrongOutput1DType => {
                        let out1 = engine.exp_read(inputs[0].clone())?;
                        Ok(vec![out0, out1])
                    }
                    MultiOutBehavior::WrongOutput1Shape => {
                        let bad_len = len.saturating_sub(1).max(1);
                        let bad_len = if bad_len == len { len + 1 } else { bad_len };
                        let out1 = Tensor::from_vec_col_major(
                            vec![bad_len],
                            (0..bad_len as i64).collect(),
                        )?;
                        Ok(vec![out0, out1])
                    }
                    MultiOutBehavior::WrongOutputCount => Ok(vec![out0]),
                }
            }
            Self::OwnerFallback => {
                let out = engine.neg_read(inputs[0].clone())?;
                Ok(vec![out])
            }
            Self::ValidFusible { calls } => {
                calls.fetch_add(1, Ordering::SeqCst);
                Ok(execute_fusible_body(&ValidFusibleExt, inputs, engine)?)
            }
        }
    }
}

impl PreparedOperationExecutor for TestExecutor {
    fn execute(
        &self,
        context: &mut ErasedExecutionContext<'_>,
        _extension_caches: &mut ExtensionCacheStore,
        inputs: &[TensorRead<'_>],
    ) -> tenferro_runtime::Result<Vec<Tensor>> {
        let engine = context
            .downcast_mut::<CpuEngine>(ExecutionContextIdentity::of::<CpuEngine>())
            .map_err(|source| {
                Error::runtime_state_source("test-ext", ErrorPhase::Execution, source)
            })?;
        self.run_on_engine(engine, inputs)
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
        self.run_on_engine(session, inputs)
    }
}

#[derive(Debug)]
struct TestExtEngine {
    family_id: &'static str,
    engine_id: EngineId,
    calls: Arc<AtomicUsize>,
}

impl ExtensionEngine for TestExtEngine {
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
        let executor = if let Some(op) = request
            .operation()
            .as_any()
            .downcast_ref::<ShapeMismatchExt>()
        {
            TestExecutor::ShapeMismatch {
                kernel: op.kernel.clone(),
                calls: Arc::clone(&self.calls),
            }
        } else if request.operation().as_any().is::<DtypeMismatchExt>() {
            TestExecutor::DtypeMismatch {
                calls: Arc::clone(&self.calls),
            }
        } else if let Some(op) = request.operation().as_any().downcast_ref::<MultiOutExt>() {
            TestExecutor::MultiOut {
                behavior: op.behavior,
            }
        } else if request.operation().as_any().is::<OwnerFallbackExt>() {
            TestExecutor::OwnerFallback
        } else if request.operation().as_any().is::<ValidFusibleExt>() {
            TestExecutor::ValidFusible {
                calls: Arc::clone(&self.calls),
            }
        } else {
            return Ok(PrepareCapability::Unsupported(
                tenferro_runtime::UnsupportedReason::Operation {
                    operation: request.operation().family_id(),
                },
            ));
        };
        Ok(PrepareCapability::Prepared(
            PreparedOperationPlan::executable(
                Arc::new(TestPreparedOp {
                    binding: request.binding().clone(),
                }),
                Arc::new(executor),
            ),
        ))
    }
}

#[derive(Debug)]
struct TestExtModule {
    module_id: ExtensionModuleId,
    family_id: &'static str,
    engine_id: EngineId,
    calls: Arc<AtomicUsize>,
}

impl ExtensionModule for TestExtModule {
    fn module_id(&self) -> &ExtensionModuleId {
        &self.module_id
    }

    fn configure(
        &self,
        registrar: &mut ExtensionModuleRegistrar<'_>,
    ) -> Result<(), tenferro_runtime::ExtensionModuleError> {
        registrar.register_engine(Arc::new(TestExtEngine {
            family_id: self.family_id,
            engine_id: self.engine_id.clone(),
            calls: Arc::clone(&self.calls),
        }))?;
        registrar
            .register_planning_config(self.engine_id.clone(), Arc::new(TestConfig(self.family_id)))
    }
}

fn build_runtime(engine: &CpuEngine) -> (Runtime, Arc<AtomicUsize>) {
    let engine_id = tenferro_cpu::runtime_engine_id().unwrap();
    let calls = Arc::new(AtomicUsize::new(0));
    let mut builder = Runtime::builder();
    builder
        .register_engine(tenferro_cpu::runtime_engine_registration(engine).unwrap())
        .unwrap();
    for (suffix, family_id) in [
        ("shape", SHAPE_MISMATCH_FAMILY),
        ("dtype", DTYPE_MISMATCH_FAMILY),
        ("multi", MULTI_OUT_FAMILY),
        ("owner", OWNER_FALLBACK_FAMILY),
        ("valid", VALID_FUSIBLE_FAMILY),
    ] {
        builder
            .install_extension_module(Arc::new(TestExtModule {
                module_id: ExtensionModuleId::new(format!(
                    "tenferro-tests.output-meta-{suffix}.v1"
                ))
                .unwrap(),
                family_id,
                engine_id: engine_id.clone(),
                calls: Arc::clone(&calls),
            }))
            .unwrap();
    }
    (builder.build().unwrap(), calls)
}

fn run_program(
    runtime: &Runtime,
    engine: &mut CpuEngine,
    program: &CompiledGraph,
    inputs: &[&Tensor],
) -> tenferro_runtime::Result<Vec<Tensor>> {
    let reads: Vec<_> = inputs.iter().map(|t| TensorRead::from_tensor(t)).collect();
    let target = engine.target();
    let prepared = runtime.prepare(program, &reads, std::slice::from_ref(&target))?;
    let outputs = runtime.run(&mut [&mut *engine], &prepared, &reads)?;
    outputs
        .into_iter()
        .map(|out| out.into_tensor(engine).map_err(Error::from))
        .collect()
}

fn assert_output_validation_error(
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
        "{context}: expected Error::Validation(Execution, InvalidArgument(outputs)), got {error:?}"
    );
    let rendered = error.to_string();
    assert!(
        rendered.contains(family_id),
        "{context}: error {rendered:?} must name family_id {family_id:?}"
    );
    for needle in expected_substrings {
        assert!(
            rendered.contains(needle),
            "{context}: error {rendered:?} must contain {needle:?}"
        );
    }
}

fn f64_tensor(shape: &[usize]) -> Tensor {
    let len = shape.iter().product::<usize>();
    let values = (0..len).map(|i| 0.25 + (i as f64) * 0.125).collect();
    Tensor::from_vec_col_major(shape.to_vec(), values).unwrap()
}

fn compile_two_input_shape_case(
    x_shape: &[usize],
    y_shape: &[usize],
    op: ShapeMismatchExt,
    surround_with_fusible_ops: bool,
) -> CompiledGraph {
    let trace = TraceContext::new();
    let x = trace.input_concrete_shape(DType::F64, x_shape).unwrap();
    let y = trace.input_concrete_shape(DType::F64, y_shape).unwrap();
    let x_arg = if surround_with_fusible_ops {
        x.neg().unwrap()
    } else {
        x.clone()
    };
    let out = apply(Arc::new(op), &[&x_arg, &y]).unwrap().remove(0);
    let final_out = if surround_with_fusible_ops {
        out.abs().unwrap()
    } else {
        out
    };
    GraphCompiler::new()
        .compile(&[&final_out], &[&x, &y])
        .unwrap()
}

struct ShapeCase {
    label: &'static str,
    x_shape: &'static [usize],
    y_shape: &'static [usize],
    declared: DeclaredShapeMode,
    kernel: KernelShapeBehavior,
    expected_str: &'static str,
    actual_str: &'static str,
}

#[test]
fn runtime_rejects_all_shape_mismatch_reproduction_cases_standalone_and_next_to_fusible_ops() {
    let mut engine = CpuEngine::serial();
    let (runtime, _calls) = build_runtime(&engine);

    let cases = [
        ShapeCase {
            label: "row1_vector_plus_scalar_declared_scalar",
            x_shape: &[4],
            y_shape: &[],
            declared: DeclaredShapeMode::Input1,
            kernel: KernelShapeBehavior::AddBroadcast,
            expected_str: "[]",
            actual_str: "[4]",
        },
        ShapeCase {
            label: "row2_vector4_vector3_declared_3",
            x_shape: &[4],
            y_shape: &[3],
            declared: DeclaredShapeMode::Input1,
            kernel: KernelShapeBehavior::ExpNegInput0,
            expected_str: "[3]",
            actual_str: "[4]",
        },
        ShapeCase {
            label: "row3_matrix2x2_vector4_declared_4",
            x_shape: &[2, 2],
            y_shape: &[4],
            declared: DeclaredShapeMode::Input1,
            kernel: KernelShapeBehavior::ExpNegInput0,
            expected_str: "[4]",
            actual_str: "[2, 2]",
        },
        ShapeCase {
            label: "row4_matching_inputs_4_declared_2x2",
            x_shape: &[4],
            y_shape: &[4],
            declared: DeclaredShapeMode::Fixed(vec![2, 2]),
            kernel: KernelShapeBehavior::ExpNegInput0,
            expected_str: "[2, 2]",
            actual_str: "[4]",
        },
    ];

    for case in cases {
        let x = f64_tensor(case.x_shape);
        let y = f64_tensor(case.y_shape);
        for surround in [false, true] {
            let op = ShapeMismatchExt {
                declared: case.declared.clone(),
                kernel: case.kernel.clone(),
                expose_fusible_body: surround,
            };
            let program = compile_two_input_shape_case(case.x_shape, case.y_shape, op, surround);
            let error = run_program(&runtime, &mut engine, &program, &[&x, &y])
                .expect_err("mismatched extension output shape must fail at runtime");
            assert_output_validation_error(
                error,
                SHAPE_MISMATCH_FAMILY,
                &["output 0", case.expected_str, case.actual_str],
                &format!("{} (surround={surround})", case.label),
            );
        }
    }
}

#[test]
fn splice_guard_blocks_fusion_above_cpu_threshold_for_shape_mismatched_extension() {
    let mut engine = CpuEngine::serial();
    let (runtime, calls) = build_runtime(&engine);

    let x = f64_tensor(&[FUSED_LEN]);
    let y = f64_tensor(&[FUSED_LEN]);
    let op = ShapeMismatchExt {
        declared: DeclaredShapeMode::Fixed(vec![128, 256]),
        kernel: KernelShapeBehavior::ExpNegInput0,
        expose_fusible_body: true,
    };
    let program = compile_two_input_shape_case(&[FUSED_LEN], &[FUSED_LEN], op, true);
    let before = calls.load(Ordering::SeqCst);
    let error = run_program(&runtime, &mut engine, &program, &[&x, &y])
        .expect_err("mismatched fusible extension above fusion floor must fail");
    assert_eq!(
        calls.load(Ordering::SeqCst),
        before + 1,
        "mismatched fusible extension must stay an FFI boundary and execute its kernel once"
    );
    assert_output_validation_error(
        error,
        SHAPE_MISMATCH_FAMILY,
        &["output 0", "[128, 256]", "[32768]"],
        "large_mismatched_fusible_extension",
    );
}

#[test]
fn runtime_rejects_wrong_output_dtype_and_multi_output_mismatches() {
    let mut engine = CpuEngine::serial();
    let (runtime, _calls) = build_runtime(&engine);
    let x = f64_tensor(&[4]);

    // Single-output wrong dtype: standalone and next to fusible ops.
    for surround in [false, true] {
        let trace = TraceContext::new();
        let x_traced = trace.input_concrete_shape(DType::F64, &[4]).unwrap();
        let x_in = if surround {
            x_traced.neg().unwrap()
        } else {
            x_traced.clone()
        };
        let ext_out = apply(
            Arc::new(DtypeMismatchExt {
                declared_dtype: DType::F32,
                expose_fusible_body: surround,
            }),
            &[&x_in],
        )
        .unwrap()
        .remove(0);
        let final_out = if surround {
            ext_out.abs().unwrap()
        } else {
            ext_out
        };
        let program = GraphCompiler::new()
            .compile(&[&final_out], &[&x_traced])
            .unwrap();
        let error = run_program(&runtime, &mut engine, &program, &[&x])
            .expect_err("extension returning F64 for declared F32 must fail");
        assert_output_validation_error(
            error,
            DTYPE_MISMATCH_FAMILY,
            &["output 0", "F32", "F64"],
            &format!("wrong_dtype_surround_{surround}"),
        );
    }

    // Multi-output mixed dtype: output 1 wrong dtype, wrong shape, and wrong count.
    for (behavior, needles, label) in [
        (
            MultiOutBehavior::WrongOutput1DType,
            &["output 1", "I64", "F64"][..],
            "multi_output_1_wrong_dtype",
        ),
        (
            MultiOutBehavior::WrongOutput1Shape,
            &["output 1", "[4]", "[3]"][..],
            "multi_output_1_wrong_shape",
        ),
        (
            MultiOutBehavior::WrongOutputCount,
            &["1", "2"][..],
            "multi_output_wrong_count",
        ),
    ] {
        let trace = TraceContext::new();
        let x_traced = trace.input_concrete_shape(DType::F64, &[4]).unwrap();
        let outs = apply(Arc::new(MultiOutExt { behavior }), &[&x_traced]).unwrap();
        let refs: Vec<&TracedTensor> = outs.iter().collect();
        let program = GraphCompiler::new().compile(&refs, &[&x_traced]).unwrap();
        let error = run_program(&runtime, &mut engine, &program, &[&x])
            .expect_err("multi-output mismatch must fail");
        assert_output_validation_error(error, MULTI_OUT_FAMILY, needles, label);
    }

    // Valid multi-output mixed-dtype extension succeeds with exact results.
    let trace = TraceContext::new();
    let x_traced = trace.input_concrete_shape(DType::F64, &[4]).unwrap();
    let outs = apply(
        Arc::new(MultiOutExt {
            behavior: MultiOutBehavior::Valid,
        }),
        &[&x_traced],
    )
    .unwrap();
    let refs: Vec<&TracedTensor> = outs.iter().collect();
    let program = GraphCompiler::new().compile(&refs, &[&x_traced]).unwrap();
    let results = run_program(&runtime, &mut engine, &program, &[&x]).unwrap();
    assert_eq!(results.len(), 2);
    assert_eq!(results[0].dtype(), DType::F64);
    assert_eq!(results[1].dtype(), DType::I64);
    assert_eq!(results[1].as_slice::<i64>().unwrap(), &[0, 1, 2, 3]);
}

#[test]
fn owner_fallback_extension_rejects_wrong_shape_and_dtype() {
    let mut engine = CpuEngine::serial();
    let (runtime, _calls) = build_runtime(&engine);
    let x = f64_tensor(&[4]);

    for (behavior, needles, label) in [
        (
            OwnerFallbackBehavior::WrongShape,
            &["output 0", "[2, 2]", "[4]"][..],
            "owner_fallback_wrong_shape",
        ),
        (
            OwnerFallbackBehavior::WrongDType,
            &["output 0", "F32", "F64"][..],
            "owner_fallback_wrong_dtype",
        ),
    ] {
        let trace = TraceContext::new();
        let x_traced = trace.input_concrete_shape(DType::F64, &[4]).unwrap();
        let out = apply(Arc::new(OwnerFallbackExt { behavior }), &[&x_traced])
            .unwrap()
            .remove(0);
        let program = GraphCompiler::new().compile(&[&out], &[&x_traced]).unwrap();
        let error = run_program(&runtime, &mut engine, &program, &[&x])
            .expect_err("owner-fallback extension output mismatch must fail");
        assert_output_validation_error(error, OWNER_FALLBACK_FAMILY, needles, label);
    }
}

#[test]
fn symbolic_polymorphic_program_does_not_bypass_check_across_runs() {
    let mut engine = CpuEngine::serial();
    let (runtime, _calls) = build_runtime(&engine);

    let trace = TraceContext::new();
    let x = trace.input_symbolic_shape(DType::F64, 1).unwrap();
    let y = trace.input_symbolic_shape(DType::F64, 1).unwrap();
    let out = apply(
        Arc::new(ShapeMismatchExt {
            declared: DeclaredShapeMode::Input1,
            kernel: KernelShapeBehavior::ExpNegInput0,
            expose_fusible_body: true,
        }),
        &[&x.neg().unwrap(), &y],
    )
    .unwrap()
    .remove(0);
    let final_out = out.abs().unwrap();
    let program = GraphCompiler::new()
        .compile(&[&final_out], &[&x, &y])
        .unwrap();

    // Run 1: matching concrete shapes succeed.
    let x4 = f64_tensor(&[4]);
    let y4 = f64_tensor(&[4]);
    let ok = run_program(&runtime, &mut engine, &program, &[&x4, &y4]).unwrap();
    assert_eq!(ok[0].shape(), &[4]);

    // Run 2 on the same runtime and compiled graph: mismatched shapes must fail.
    let y3 = f64_tensor(&[3]);
    let error = run_program(&runtime, &mut engine, &program, &[&x4, &y3])
        .expect_err("polymorphic prepared program must reject mismatched shapes on later run");
    assert_output_validation_error(
        error,
        SHAPE_MISMATCH_FAMILY,
        &["output 0", "[3]", "[4]"],
        "symbolic_polymorphic_second_run",
    );
}

#[test]
fn valid_fusible_extension_retains_fusion_for_concrete_and_symbolic_inputs() {
    let mut engine = CpuEngine::serial();
    let (runtime, calls) = build_runtime(&engine);
    let x = f64_tensor(&[FUSED_LEN]);

    for symbolic in [false, true] {
        let trace = TraceContext::new();
        let x_traced = if symbolic {
            trace.input_symbolic_shape(DType::F64, 1).unwrap()
        } else {
            trace
                .input_concrete_shape(DType::F64, &[FUSED_LEN])
                .unwrap()
        };
        let out = apply(Arc::new(ValidFusibleExt), &[&x_traced.neg().unwrap()])
            .unwrap()
            .remove(0);
        let final_out = out.abs().unwrap();
        let program = GraphCompiler::new()
            .compile(&[&final_out], &[&x_traced])
            .unwrap();

        let before = calls.load(Ordering::SeqCst);
        let result = run_program(&runtime, &mut engine, &program, &[&x])
            .unwrap()
            .remove(0);
        assert_eq!(
            calls.load(Ordering::SeqCst),
            before,
            "valid fusible extension (symbolic={symbolic}) must still splice into fused region"
        );
        assert_eq!(result.shape(), &[FUSED_LEN]);
        let got = result.as_slice::<f64>().unwrap();
        let src = x.as_slice::<f64>().unwrap();
        let expected0 = (-src[0]).tanh().exp().abs();
        assert!((got[0] - expected0).abs() <= 1e-12 * expected0.abs().max(1.0));
    }
}
