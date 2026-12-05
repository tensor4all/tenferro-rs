use std::any::Any;
use std::hash::Hasher;
use std::num::NonZeroU64;
use std::sync::Arc;

use tenferro_cpu::CpuEngine;
use tenferro_ops::ext_op::ExtensionOp;
use tenferro_ops::SymDim;
use tenferro_tensor::DType;

use super::super::machinery::prepared_extension::{
    execute_prepared_extension_instruction, execute_prepared_extension_instruction_in_session,
    MissingPreparedOperationExecutorError,
};
use super::super::{
    EngineId, ExecutionContextIdentity, HardwareClassId, InputSignature, PreparedOperation,
    PreparedOperationBinding, PreparedOperationPlan, RegistrationIdentity, RuntimeEpoch, RuntimeId,
    SpecializationProjection, SpecializationRequirements,
};
use crate::exec::{ExecInstruction, ExecOp};
use crate::ExtensionCacheStore;

#[derive(Clone, Debug)]
struct TestExtension;

impl ExtensionOp for TestExtension {
    fn family_id(&self) -> &'static str {
        "runtime.dispatch-test.v1"
    }

    fn payload_hash(&self, hasher: &mut dyn Hasher) {
        hasher.write_u8(0);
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

    fn infer_output_meta(
        &self,
        ctx: &mut tenferro_ops::ExtensionShapeContext<'_>,
    ) -> tenferro_tensor::Result<Vec<(DType, Vec<SymDim>)>> {
        Ok(vec![(ctx.input_dtype(0)?, ctx.input_shape(0)?.to_vec())])
    }
}

#[derive(Debug)]
struct MetadataOnlyPreparedOperation {
    binding: PreparedOperationBinding,
    specialization: SpecializationProjection,
}

impl PreparedOperation for MetadataOnlyPreparedOperation {
    fn binding(&self) -> &PreparedOperationBinding {
        &self.binding
    }

    fn specialization(&self) -> &SpecializationProjection {
        &self.specialization
    }

    fn retained_bytes(&self) -> usize {
        0
    }
}

fn metadata_only_prepared_operation() -> Arc<dyn PreparedOperation> {
    Arc::new(MetadataOnlyPreparedOperation {
        binding: PreparedOperationBinding::new(
            RuntimeId::from_nonzero(NonZeroU64::new(1).expect("runtime id")),
            RuntimeEpoch::from_nonzero(NonZeroU64::new(1).expect("runtime epoch")),
            EngineId::new("tenferro-test.metadata-only-engine").expect("engine id"),
            RegistrationIdentity::new(
                NonZeroU64::new(1).expect("registration issuer"),
                NonZeroU64::new(1).expect("registration ordinal"),
            ),
            ExecutionContextIdentity::of::<CpuEngine>(),
            HardwareClassId::new("tenferro-test.metadata-only-hardware").expect("hardware class"),
        ),
        specialization: SpecializationRequirements::polymorphic(0)
            .project(&InputSignature::new(Vec::new()))
            .expect("empty specialization projection"),
    })
}

fn assert_missing_extension_executor(error: crate::Error) {
    let crate::Error::RuntimeStateSource { source, .. } = error else {
        panic!("missing extension executor must retain a typed source");
    };
    let missing = source
        .downcast_ref::<MissingPreparedOperationExecutorError>()
        .expect("typed missing extension executor source");
    assert_eq!(missing.family_id, TestExtension.family_id());
    assert_eq!(missing.operation_index, 0);
}

#[test]
fn missing_extension_executor_reports_typed_fields_on_both_execution_paths() {
    let instruction = ExecInstruction {
        op: ExecOp::Extension(Arc::new(TestExtension)),
        semantic_operation_index: Some(0),
        input_slots: Vec::new(),
        output_slots: Vec::new(),
        dtype: DType::F64,
        output_shapes: Vec::new().into_iter().collect(),
        output_extents: Vec::new().into_iter().collect(),
        last_use: Vec::new(),
        input_views: Vec::new(),
        effectful: false,
    };
    let operations = vec![PreparedOperationPlan::metadata(
        metadata_only_prepared_operation(),
    )];
    let mut caches = ExtensionCacheStore::new();
    let mut engine = CpuEngine::serial();

    let error = execute_prepared_extension_instruction(
        &mut engine,
        ExecutionContextIdentity::of::<CpuEngine>(),
        &[],
        &instruction,
        &TestExtension,
        &operations,
        &mut caches,
    )
    .expect_err("metadata-only extension must not execute");
    assert_missing_extension_executor(error);

    let error = execute_prepared_extension_instruction_in_session(
        &mut engine,
        &[],
        &instruction,
        &TestExtension,
        &operations,
        &mut caches,
    )
    .expect_err("metadata-only extension must not execute in a session");
    assert_missing_extension_executor(error);
}
