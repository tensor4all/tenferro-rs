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
    validate_extension_outputs, MissingPreparedOperationExecutorError,
};
use super::super::{
    EngineId, ExecutionContextIdentity, HardwareClassId, PreparedOperation,
    PreparedOperationBinding, PreparedOperationPlan, RegistrationIdentity, RuntimeEpoch, RuntimeId,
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
}

impl PreparedOperation for MetadataOnlyPreparedOperation {
    fn binding(&self) -> &PreparedOperationBinding {
        &self.binding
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

#[derive(Clone, Debug)]
struct ConstrainedOrSymbolicExtension {
    require_axis0_eq_2: bool,
    symbolic_axis1: bool,
}

impl ExtensionOp for ConstrainedOrSymbolicExtension {
    fn family_id(&self) -> &'static str {
        "runtime.validate-outputs-test.v1"
    }

    fn payload_hash(&self, hasher: &mut dyn Hasher) {
        hasher.write_u8(u8::from(self.require_axis0_eq_2));
        hasher.write_u8(u8::from(self.symbolic_axis1));
    }

    fn payload_eq(&self, other: &dyn ExtensionOp) -> bool {
        other.as_any().downcast_ref::<Self>().is_some_and(|rhs| {
            self.require_axis0_eq_2 == rhs.require_axis0_eq_2
                && self.symbolic_axis1 == rhs.symbolic_axis1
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

    fn infer_output_meta(
        &self,
        ctx: &mut tenferro_ops::ExtensionShapeContext<'_>,
    ) -> tenferro_tensor::Result<Vec<(DType, Vec<SymDim>)>> {
        if self.require_axis0_eq_2 {
            let axis0 = ctx.input_axis(0, 0)?;
            ctx.require_equal(axis0, SymDim::from(2))?;
        }
        let shape = if self.symbolic_axis1 {
            vec![ctx.input_axis(0, 0)?, SymDim::tensor_axis(99, 1)]
        } else {
            ctx.input_shape(0)?.to_vec()
        };
        Ok(vec![(ctx.input_dtype(0)?, shape)])
    }
}

#[test]
fn validate_extension_outputs_checks_constraints_and_unresolved_symbolic_axes() {
    use tenferro_tensor::{Tensor, TensorRead, ValidationError};

    let input3 = Tensor::from_vec_col_major(vec![3], vec![1.0_f64, 2.0, 3.0]).unwrap();
    let reads3 = [TensorRead::from_tensor(&input3)];

    // Concrete constraint `axis0 == 2` fails when input has shape [3].
    let constrained = ConstrainedOrSymbolicExtension {
        require_axis0_eq_2: true,
        symbolic_axis1: false,
    };
    let err = validate_extension_outputs(&constrained, &reads3, std::slice::from_ref(&input3), &[])
        .expect_err("violated concrete shape constraint must fail");
    assert!(matches!(
        &err,
        crate::Error::Validation {
            op: "extension",
            phase: crate::ErrorPhase::Execution,
            source: ValidationError::InvalidArgument {
                argument: "inputs",
                ..
            },
        }
    ));
    assert!(err.to_string().contains("3 != 2"));

    // Unresolved symbolic axis 1: matching concrete axis 0 and rank passes,
    // while mismatched concrete axis 0 or rank fails with formatted symbolic dim.
    let symbolic = ConstrainedOrSymbolicExtension {
        require_axis0_eq_2: false,
        symbolic_axis1: true,
    };
    let ok_out = Tensor::from_vec_col_major(vec![3, 5], vec![0.0_f64; 15]).unwrap();
    validate_extension_outputs(&symbolic, &reads3, &[ok_out], &[])
        .expect("matching rank and concrete axis should pass with unresolved symbolic axis");

    let bad_axis0 = Tensor::from_vec_col_major(vec![2, 5], vec![0.0_f64; 10]).unwrap();
    let err_axis0 = validate_extension_outputs(&symbolic, &reads3, &[bad_axis0], &[])
        .expect_err("concrete axis mismatch alongside symbolic axis must fail");
    let rendered = err_axis0.to_string();
    assert!(rendered.contains("output 0"));
    assert!(rendered.contains("[2, 5]"));

    let bad_rank = Tensor::from_vec_col_major(vec![3], vec![0.0_f64; 3]).unwrap();
    let err_rank = validate_extension_outputs(&symbolic, &reads3, &[bad_rank], &[])
        .expect_err("rank mismatch alongside symbolic axis must fail");
    assert!(err_rank.to_string().contains("output 0"));
}
