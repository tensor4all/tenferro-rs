use super::*;
use crate::{Error, ErrorPhase};
use tenferro_tensor::{ErrorKind, ShapeMismatch, ValidationError};

#[derive(Clone, Debug)]
struct AxisEqualityExtension;

impl ExtensionOp for AxisEqualityExtension {
    fn family_id(&self) -> &'static str {
        "test.axis-equality.v1"
    }

    fn payload_hash(&self, _hasher: &mut dyn std::hash::Hasher) {}

    fn payload_eq(&self, other: &dyn ExtensionOp) -> bool {
        other.as_any().downcast_ref::<Self>().is_some()
    }

    fn clone_arc(&self) -> std::sync::Arc<dyn ExtensionOp> {
        std::sync::Arc::new(self.clone())
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn input_count(&self) -> usize {
        2
    }

    fn output_count(&self) -> usize {
        1
    }

    fn infer_output_meta(
        &self,
        ctx: &mut tenferro_ops::ExtensionShapeContext<'_>,
    ) -> tenferro_tensor::Result<Vec<(DType, Vec<SymDim>)>> {
        ctx.require_axes_equal((0, 0), (1, 0))?;
        Ok(vec![(ctx.input_dtype(0)?, ctx.input_shape(0)?.to_vec())])
    }
}

#[derive(Clone, Debug)]
struct IdentityShapeExtension;

impl ExtensionOp for IdentityShapeExtension {
    fn family_id(&self) -> &'static str {
        "test.identity-shape.v1"
    }

    fn payload_hash(&self, _hasher: &mut dyn std::hash::Hasher) {}

    fn payload_eq(&self, other: &dyn ExtensionOp) -> bool {
        other.as_any().downcast_ref::<Self>().is_some()
    }

    fn clone_arc(&self) -> std::sync::Arc<dyn ExtensionOp> {
        std::sync::Arc::new(self.clone())
    }

    fn as_any(&self) -> &dyn std::any::Any {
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

#[derive(Clone, Debug)]
struct NestedShapeExtension;

impl ExtensionOp for NestedShapeExtension {
    fn family_id(&self) -> &'static str {
        "test.nested-shape.v1"
    }

    fn payload_hash(&self, _hasher: &mut dyn std::hash::Hasher) {}

    fn payload_eq(&self, other: &dyn ExtensionOp) -> bool {
        other.as_any().downcast_ref::<Self>().is_some()
    }

    fn clone_arc(&self) -> std::sync::Arc<dyn ExtensionOp> {
        std::sync::Arc::new(self.clone())
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn input_count(&self) -> usize {
        2
    }

    fn output_count(&self) -> usize {
        1
    }

    fn infer_output_meta(
        &self,
        ctx: &mut tenferro_ops::ExtensionShapeContext<'_>,
    ) -> tenferro_tensor::Result<Vec<(DType, Vec<SymDim>)>> {
        let first = ctx.input_axis(0, 0)?;
        let second = ctx.input_axis(1, 0)?;
        let output = (first.clone() + second.clone() * 2) / 3;
        let rhs = (second * (first + 1)) / 4;
        ctx.require_equal(output.clone(), rhs)?;
        Ok(vec![(ctx.input_dtype(0)?, vec![output])])
    }
}

#[test]
fn extension_shape_context_preserves_unary_program_input_index() {
    let source = DimExpr::InputDim {
        input_idx: 7,
        axis: 2,
    };

    let inferred = infer_extension_output_meta_with_constraints(
        &IdentityShapeExtension,
        &[DType::F64],
        &[std::slice::from_ref(&source)],
        &[],
    )
    .unwrap();

    assert_eq!(inferred.output_metas, vec![(DType::F64, vec![source])]);
}

#[test]
fn extension_shape_context_substitutes_reordered_nested_input_expressions() {
    let first = DimExpr::floor_div(
        DimExpr::mul(
            DimExpr::add(
                DimExpr::InputDim {
                    input_idx: 7,
                    axis: 2,
                },
                DimExpr::Const(3),
            ),
            DimExpr::InputDim {
                input_idx: 4,
                axis: 1,
            },
        ),
        DimExpr::Const(2),
    );
    let second = DimExpr::add(
        DimExpr::InputDim {
            input_idx: 1,
            axis: 0,
        },
        DimExpr::Const(5),
    );
    let expected_lhs = DimExpr::floor_div(
        DimExpr::add(
            first.clone(),
            DimExpr::mul(second.clone(), DimExpr::Const(2)),
        ),
        DimExpr::Const(3),
    );
    let expected_rhs = DimExpr::floor_div(
        DimExpr::mul(
            second.clone(),
            DimExpr::add(first.clone(), DimExpr::Const(1)),
        ),
        DimExpr::Const(4),
    );

    let inferred = infer_extension_output_meta_with_constraints(
        &NestedShapeExtension,
        &[DType::F64, DType::F64],
        &[std::slice::from_ref(&first), std::slice::from_ref(&second)],
        &[],
    )
    .unwrap();

    assert_eq!(
        inferred.output_metas,
        vec![(DType::F64, vec![expected_lhs.clone()])]
    );
    assert_eq!(inferred.constraints.len(), 1);
    assert_eq!(inferred.constraints[0].lhs, expected_lhs);
    assert_eq!(inferred.constraints[0].rhs, expected_rhs);
}

#[test]
fn extension_shape_context_preserves_canonical_local_axis_mapping() {
    let first = DimExpr::InputDim {
        input_idx: 0,
        axis: 0,
    };
    let second = DimExpr::InputDim {
        input_idx: 1,
        axis: 0,
    };

    let inferred = infer_extension_output_meta_with_constraints(
        &AxisEqualityExtension,
        &[DType::F64, DType::F64],
        &[std::slice::from_ref(&first), std::slice::from_ref(&second)],
        &[],
    )
    .unwrap();

    assert_eq!(inferred.constraints.len(), 1);
    assert_eq!(inferred.constraints[0].lhs, first);
    assert_eq!(inferred.constraints[0].rhs, second);
}

#[test]
fn extension_shape_context_converts_axis_equality_to_runtime_constraint() {
    let first_shape = [DimExpr::InputDim {
        input_idx: 9,
        axis: 3,
    }];
    let second_shape = [DimExpr::InputDim {
        input_idx: 2,
        axis: 4,
    }];

    let inferred = infer_extension_output_meta_with_constraints(
        &AxisEqualityExtension,
        &[DType::F64, DType::F64],
        &[&first_shape, &second_shape],
        &[],
    )
    .unwrap();

    assert_eq!(inferred.output_metas.len(), 1);
    assert_eq!(inferred.constraints.len(), 1);
    assert_eq!(
        inferred.constraints[0].relation,
        tenferro_ops::ShapeRelation::Equal
    );
    assert_eq!(
        inferred.constraints[0].source,
        crate::shape_constraint::ConstraintSource {
            family_id: "test.axis-equality.v1",
            instruction_index: None,
        }
    );
    assert_eq!(
        inferred.constraints[0].lhs,
        DimExpr::InputDim {
            input_idx: 9,
            axis: 3,
        }
    );
    assert_eq!(
        inferred.constraints[0].rhs,
        DimExpr::InputDim {
            input_idx: 2,
            axis: 4,
        }
    );

    let source = inferred.constraints[0].source.clone().with_instruction(7);
    assert_eq!(source.instruction_index, Some(7));
}

#[test]
fn promote_same_returns_same() {
    assert_eq!(promote_dtype(DType::F64, DType::F64), DType::F64);
    assert_eq!(promote_dtype(DType::C64, DType::C64), DType::C64);
    assert_eq!(promote_dtype(DType::I64, DType::I64), DType::I64);
}

#[test]
fn promote_i64_to_float() {
    assert_eq!(promote_dtype(DType::I64, DType::F64), DType::F64);
    assert_eq!(promote_dtype(DType::F64, DType::I64), DType::F64);
    assert_eq!(promote_dtype(DType::I64, DType::F32), DType::F64);
    assert_eq!(promote_dtype(DType::F32, DType::I64), DType::F64);
}

#[test]
fn promote_i64_to_complex() {
    assert_eq!(promote_dtype(DType::I64, DType::C64), DType::C64);
    assert_eq!(promote_dtype(DType::C64, DType::I64), DType::C64);
    assert_eq!(promote_dtype(DType::I64, DType::C32), DType::C64);
    assert_eq!(promote_dtype(DType::C32, DType::I64), DType::C64);
}

#[test]
fn promote_float_to_wider_float() {
    assert_eq!(promote_dtype(DType::F32, DType::F64), DType::F64);
    assert_eq!(promote_dtype(DType::F64, DType::F32), DType::F64);
}

#[test]
fn promote_float_to_complex() {
    assert_eq!(promote_dtype(DType::F32, DType::C32), DType::C32);
    assert_eq!(promote_dtype(DType::F64, DType::C64), DType::C64);
    assert_eq!(promote_dtype(DType::F64, DType::C32), DType::C64);
    assert_eq!(promote_dtype(DType::F32, DType::C64), DType::C64);
}

#[test]
fn promote_complex_to_wider_complex() {
    assert_eq!(promote_dtype(DType::C32, DType::C64), DType::C64);
    assert_eq!(promote_dtype(DType::C64, DType::C32), DType::C64);
}

#[test]
fn promote_dtypes_fold() {
    assert_eq!(
        promote_dtypes([DType::I64, DType::F32, DType::C64]),
        DType::C64
    );
    assert_eq!(promote_dtypes([DType::F32, DType::F64]), DType::F64);
    assert_eq!(promote_dtypes([]), DType::F64); // empty -> F64 default
}

#[test]
fn ordered_ops_reject_complex_dtypes() {
    let cases = [
        (
            StdTensorOp::Compare(tenferro_tensor::CompareDir::Lt),
            vec![DType::C64, DType::C64],
        ),
        (StdTensorOp::Maximum, vec![DType::C32, DType::C32]),
        (StdTensorOp::Minimum, vec![DType::C64, DType::C64]),
        (StdTensorOp::Rem, vec![DType::C64, DType::C64]),
        (StdTensorOp::Clamp, vec![DType::C64, DType::C64, DType::C64]),
        (StdTensorOp::ReduceMax { axes: vec![0] }, vec![DType::C64]),
        (StdTensorOp::ReduceMin { axes: vec![0] }, vec![DType::C32]),
    ];

    for (op, dtypes) in cases {
        let err = infer_output_dtype(&op, &dtypes).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::Unsupported);
        assert_eq!(err.phase(), Some(ErrorPhase::Compile));
        let message = err.to_string();
        assert!(message.contains("complex"), "{op:?}: {message}");
        assert!(message.contains("total order"), "{op:?}: {message}");
    }
}

#[test]
fn equality_compare_accepts_complex_dtypes() {
    let dtype = infer_output_dtype(
        &StdTensorOp::Compare(tenferro_tensor::CompareDir::Eq),
        &[DType::C64, DType::C64],
    )
    .unwrap();

    assert_eq!(dtype, DType::Bool);
}

#[test]
fn ordered_dtype_rejection_uses_the_discovery_phase() {
    let err = infer_output_dtype_at(
        &StdTensorOp::Rem,
        &[DType::C64, DType::C64],
        ErrorPhase::GraphBuild,
    )
    .unwrap_err();

    assert_eq!(err.kind(), ErrorKind::Unsupported);
    assert_eq!(err.phase(), Some(ErrorPhase::GraphBuild));
    assert!(err
        .to_string()
        .contains("Rem does not support complex dtypes"));
}

#[test]
fn invalid_shape_configs_return_errors_instead_of_panicking() {
    let shape = DimExpr::from_concrete(&[2, 3]);

    let bad_pad = StdTensorOp::Pad(PadConfig {
        edge_padding_low: vec![0],
        edge_padding_high: vec![0, 0],
        interior_padding: vec![0, 0],
    });
    assert!(infer_output_shapes(&bad_pad, &[&shape]).is_err());

    let bad_slice = StdTensorOp::Slice(SliceConfig {
        starts: vec![2],
        limits: vec![1],
        strides: vec![1],
    });
    assert!(infer_output_shapes(&bad_slice, &[&shape[..1]]).is_err());

    let bad_pad_to_match = StdTensorOp::PadToMatch { axis: 2 };
    assert!(infer_output_shapes(&bad_pad_to_match, &[&shape, &shape]).is_err());

    let bad_concat = StdTensorOp::Concatenate {
        axis: 2,
        input_count: 2,
    };
    assert!(infer_output_shapes(&bad_concat, &[&shape, &shape]).is_err());
}

#[test]
fn reduction_shape_inference_rejects_invalid_axes() {
    let shape = DimExpr::from_concrete(&[2, 3]);
    let invalid_ops = [
        StdTensorOp::ReduceSum { axes: vec![2] },
        StdTensorOp::ReduceProd { axes: vec![0, 0] },
        StdTensorOp::ReduceMax { axes: vec![3] },
        StdTensorOp::ReduceMin { axes: vec![1, 1] },
    ];

    for op in invalid_ops {
        assert!(infer_output_shapes(&op, &[&shape]).is_err(), "{op:?}");
    }
}

#[test]
fn transpose_shape_inference_rejects_invalid_permutations() {
    let shape = DimExpr::from_concrete(&[2, 3]);
    let invalid_ops = [
        StdTensorOp::Transpose { perm: vec![0] },
        StdTensorOp::Transpose { perm: vec![0, 0] },
        StdTensorOp::Transpose { perm: vec![0, 2] },
    ];

    for op in invalid_ops {
        assert!(infer_output_shapes(&op, &[&shape]).is_err(), "{op:?}");
    }
}

#[test]
fn dot_general_shape_inference_rejects_invalid_dimension_numbers() {
    let lhs = DimExpr::from_concrete(&[2, 3]);
    let rhs = DimExpr::from_concrete(&[3, 2]);

    let contracting_oob = StdTensorOp::DotGeneral {
        config: DotGeneralConfig {
            lhs_contracting_dims: [2].as_slice().into(),
            rhs_contracting_dims: [0].as_slice().into(),
            lhs_batch_dims: [].as_slice().into(),
            rhs_batch_dims: [].as_slice().into(),
        },
    };
    let batch_oob = StdTensorOp::DotGeneral {
        config: DotGeneralConfig {
            lhs_contracting_dims: [1].as_slice().into(),
            rhs_contracting_dims: [0].as_slice().into(),
            lhs_batch_dims: [2].as_slice().into(),
            rhs_batch_dims: [1].as_slice().into(),
        },
    };

    assert!(infer_output_shapes(&contracting_oob, &[&lhs, &rhs]).is_err());
    assert!(infer_output_shapes(&batch_oob, &[&lhs, &rhs]).is_err());
}

#[test]
fn concatenate_rejects_non_axis_dimension_mismatch() {
    let lhs = DimExpr::from_concrete(&[2, 3]);
    let rhs = DimExpr::from_concrete(&[4, 3]);
    let op = StdTensorOp::Concatenate {
        axis: 1,
        input_count: 2,
    };

    let err = infer_output_shapes(&op, &[&lhs, &rhs]).unwrap_err();

    assert!(matches!(
        &err,
        Error::Validation {
            phase: ErrorPhase::Compile,
            source: ValidationError::InvalidArgument {
                argument: "shapes",
                ..
            },
            ..
        }
    ));
}

#[test]
fn concatenate_rejects_input_free_compound_non_axis_mismatch() {
    // `Add(Const(1), Const(2))` is statically 3, so the non-axis mismatch with
    // `Const(2)` must be rejected at compile time even though the right-hand
    // extent is not a bare `Const`.
    let lhs = DimExpr::from_concrete(&[2, 3]);
    let rhs = vec![
        DimExpr::add(DimExpr::Const(1), DimExpr::Const(2)),
        DimExpr::Const(3),
    ];
    let op = StdTensorOp::Concatenate {
        axis: 1,
        input_count: 2,
    };

    let err = infer_output_shapes(&op, &[&lhs, &rhs]).unwrap_err();

    assert!(matches!(
        &err,
        Error::Validation {
            phase: ErrorPhase::Compile,
            source: ValidationError::InvalidArgument {
                argument: "shapes",
                ..
            },
            ..
        }
    ));
}

#[test]
fn concatenate_dtype_folds_over_every_input() {
    // #2599: the dtype arm read input 1, so a one-input `Concatenate` failed
    // to compile even though a single input is valid.
    let single = StdTensorOp::Concatenate {
        axis: 0,
        input_count: 1,
    };
    assert_eq!(
        infer_output_dtype(&single, &[DType::F32]).unwrap(),
        DType::F32
    );
    assert!(infer_output_dtype(&single, &[]).is_err());

    // With three inputs the result must see the third, not only the first two.
    let three = StdTensorOp::Concatenate {
        axis: 0,
        input_count: 3,
    };
    assert_eq!(
        infer_output_dtype(&three, &[DType::F32, DType::F32, DType::F64]).unwrap(),
        DType::F64
    );
}

#[test]
fn gather_rejects_duplicate_offset_and_collapsed_slice_dims() {
    let operand = DimExpr::from_concrete(&[4, 5]);
    let indices = DimExpr::from_concrete(&[2, 2]);
    let duplicate_offset_dims = StdTensorOp::Gather(GatherConfig {
        offset_dims: vec![1, 1],
        collapsed_slice_dims: vec![],
        start_index_map: vec![0],
        index_vector_dim: 1,
        slice_sizes: vec![1, 5],
    });
    let duplicate_collapsed_slice_dims = StdTensorOp::Gather(GatherConfig {
        offset_dims: vec![1],
        collapsed_slice_dims: vec![0, 0],
        start_index_map: vec![0],
        index_vector_dim: 1,
        slice_sizes: vec![1, 5],
    });

    assert!(infer_output_shapes(&duplicate_offset_dims, &[&operand, &indices]).is_err());
    assert!(infer_output_shapes(&duplicate_collapsed_slice_dims, &[&operand, &indices]).is_err());
}

/// #2042: a slice limit beyond a *concrete* operand extent is a build-time
/// failure, like the `slice_axis` builder and both backends already report. The
/// arm computed the extent from the config alone and published a phantom output
/// shape, so the invalid config built and failed only at execution.
#[test]
fn slice_rejects_concrete_limits_beyond_the_operand_extent() {
    let operand = DimExpr::from_concrete(&[4]);
    let op = StdTensorOp::Slice(SliceConfig {
        starts: vec![0],
        limits: vec![100],
        strides: vec![1],
    });
    let err = infer_output_shapes(&op, &[&operand]).unwrap_err();
    assert!(
        matches!(
            &err,
            Error::Validation {
                phase: ErrorPhase::Compile,
                source: ValidationError::InvalidSliceBounds {
                    start: 0,
                    end: 100,
                    axis_len: 4
                },
                ..
            }
        ),
        "unexpected error: {err}"
    );

    // A concrete limit that fits still builds with the extent the slice selects.
    let fits = StdTensorOp::Slice(SliceConfig {
        starts: vec![1],
        limits: vec![4],
        strides: vec![1],
    });
    assert_eq!(
        infer_output_shapes(&fits, &[&operand]).unwrap(),
        vec![vec![DimExpr::Const(3)]]
    );

    // A symbolic extent defers the bound: a limit that may still fit is not
    // rejected here, and the backends check it against the bound tensor.
    let symbolic = vec![DimExpr::InputDim {
        input_idx: 0,
        axis: 0,
    }];
    assert_eq!(
        infer_output_shapes(&op, &[&symbolic]).unwrap(),
        vec![vec![DimExpr::Const(100)]]
    );
}

#[test]
fn gather_rejects_concrete_slice_sizes_larger_than_operand_dims() {
    let operand = DimExpr::from_concrete(&[4, 5]);
    let indices = DimExpr::from_concrete(&[2, 1]);
    let op = StdTensorOp::Gather(GatherConfig {
        offset_dims: vec![1, 2],
        collapsed_slice_dims: vec![],
        start_index_map: vec![0],
        index_vector_dim: 1,
        slice_sizes: vec![5, 5],
    });

    let err = infer_output_shapes(&op, &[&operand, &indices]).unwrap_err();
    assert!(matches!(
        &err,
        Error::Validation {
            phase: ErrorPhase::Compile,
            source: ValidationError::ShapeMismatch(source),
            ..
        } if matches!(
            source.as_ref(),
            ShapeMismatch::ExpectedActual { expected, actual }
                if expected.as_slice() == [4] && actual.as_slice() == [5]
        )
    ));
}

#[test]
fn invalid_structural_shape_rules_return_errors() {
    let shape = DimExpr::from_concrete(&[2, 3]);

    let missing_rhs = StdTensorOp::Mul;
    assert!(infer_output_shapes(&missing_rhs, &[&shape]).is_err());

    let extract_axis_oob = StdTensorOp::ExtractDiag {
        axis_a: 0,
        axis_b: 2,
    };
    assert!(infer_output_shapes(&extract_axis_oob, &[&shape]).is_err());

    let extract_duplicate_axis = StdTensorOp::ExtractDiag {
        axis_a: 1,
        axis_b: 1,
    };
    assert!(infer_output_shapes(&extract_duplicate_axis, &[&shape]).is_err());

    let embed_axis_a_oob = StdTensorOp::EmbedDiag {
        axis_a: 2,
        axis_b: 0,
    };
    assert!(infer_output_shapes(&embed_axis_a_oob, &[&shape]).is_err());

    let embed_axis_b_oob = StdTensorOp::EmbedDiag {
        axis_a: 0,
        axis_b: 3,
    };
    assert!(infer_output_shapes(&embed_axis_b_oob, &[&shape]).is_err());

    let truncate_axis_oob = StdTensorOp::DynamicTruncate { axis: 2 };
    assert!(infer_output_shapes(&truncate_axis_oob, &[&shape]).is_err());
    assert!(infer_output_extents(&truncate_axis_oob, &[&shape]).is_err());

    let reference = DimExpr::from_concrete(&[2]);
    let pad_reference_axis_oob = StdTensorOp::PadToMatch { axis: 1 };
    assert!(infer_output_shapes(&pad_reference_axis_oob, &[&shape, &reference]).is_err());
}

#[test]
fn gather_shape_rules_validate_dynamic_slice_metadata() {
    let operand = DimExpr::from_concrete(&[4, 5]);
    let indices = DimExpr::from_concrete(&[2, 2]);

    let slice_rank_mismatch = StdTensorOp::Gather(GatherConfig {
        offset_dims: vec![1],
        collapsed_slice_dims: vec![0],
        start_index_map: vec![0],
        index_vector_dim: 1,
        slice_sizes: vec![1],
    });
    assert!(infer_output_shapes(&slice_rank_mismatch, &[&operand, &indices]).is_err());

    let index_vector_oob = StdTensorOp::Gather(GatherConfig {
        offset_dims: vec![1],
        collapsed_slice_dims: vec![0],
        start_index_map: vec![0],
        index_vector_dim: 3,
        slice_sizes: vec![1, 5],
    });
    assert!(infer_output_shapes(&index_vector_oob, &[&operand, &indices]).is_err());

    let collapsed_axis_oob = StdTensorOp::Gather(GatherConfig {
        offset_dims: vec![1],
        collapsed_slice_dims: vec![2],
        start_index_map: vec![0],
        index_vector_dim: 1,
        slice_sizes: vec![1, 5],
    });
    assert!(infer_output_shapes(&collapsed_axis_oob, &[&operand, &indices]).is_err());

    let offset_len_mismatch = StdTensorOp::Gather(GatherConfig {
        offset_dims: vec![],
        collapsed_slice_dims: vec![0],
        start_index_map: vec![0],
        index_vector_dim: 1,
        slice_sizes: vec![1, 5],
    });
    assert!(infer_output_shapes(&offset_len_mismatch, &[&operand, &indices]).is_err());

    let offset_axis_oob = StdTensorOp::Gather(GatherConfig {
        offset_dims: vec![2],
        collapsed_slice_dims: vec![0],
        start_index_map: vec![0],
        index_vector_dim: 1,
        slice_sizes: vec![1, 5],
    });
    assert!(infer_output_shapes(&offset_axis_oob, &[&operand, &indices]).is_err());

    let unresolved_dynamic_slice_size = StdTensorOp::GatherDynamicSliceSizes {
        offset_dims: vec![1],
        collapsed_slice_dims: vec![0],
        start_index_map: vec![0],
        index_vector_dim: 1,
        slice_sizes: vec![
            DimExpr::Const(1),
            DimExpr::InputDim {
                input_idx: 2,
                axis: 0,
            },
        ],
    };
    assert!(infer_output_shapes(&unresolved_dynamic_slice_size, &[&operand, &indices]).is_err());
}

#[test]
fn slice_and_pad_shape_rules_validate_arithmetic() {
    let shape = DimExpr::from_concrete(&[4, 5]);

    let bad_slice_rank = StdTensorOp::Slice(SliceConfig {
        starts: vec![0],
        limits: vec![4, 5],
        strides: vec![1, 1],
    });
    assert!(infer_output_shapes(&bad_slice_rank, &[&shape]).is_err());

    let bad_slice_bounds = StdTensorOp::Slice(SliceConfig {
        starts: vec![3, 0],
        limits: vec![2, 5],
        strides: vec![1, 1],
    });
    assert!(infer_output_shapes(&bad_slice_bounds, &[&shape]).is_err());

    let zero_slice_stride = StdTensorOp::Slice(SliceConfig {
        starts: vec![0, 0],
        limits: vec![4, 5],
        strides: vec![0, 1],
    });
    assert!(infer_output_shapes(&zero_slice_stride, &[&shape]).is_err());

    let bad_pad_rank = StdTensorOp::Pad(PadConfig {
        edge_padding_low: vec![0],
        edge_padding_high: vec![0, 0],
        interior_padding: vec![0, 0],
    });
    assert!(infer_output_shapes(&bad_pad_rank, &[&shape]).is_err());

    let negative_interior_pad = StdTensorOp::Pad(PadConfig {
        edge_padding_low: vec![0, 0],
        edge_padding_high: vec![0, 0],
        interior_padding: vec![-1, 0],
    });
    assert!(infer_output_shapes(&negative_interior_pad, &[&shape]).is_err());

    let symbolic_shape = vec![DimExpr::InputDim {
        input_idx: 0,
        axis: 0,
    }];
    let symbolic_negative_edge_pad = StdTensorOp::Pad(PadConfig {
        edge_padding_low: vec![-2],
        edge_padding_high: vec![0],
        interior_padding: vec![0],
    });
    assert!(infer_output_shapes(&symbolic_negative_edge_pad, &[&symbolic_shape]).is_ok());

    let symbolic_interior_pad = StdTensorOp::Pad(PadConfig {
        edge_padding_low: vec![1],
        edge_padding_high: vec![2],
        interior_padding: vec![1],
    });
    assert!(infer_output_shapes(&symbolic_interior_pad, &[&symbolic_shape]).is_ok());

    let overflowing_edge_pad = StdTensorOp::Pad(PadConfig {
        edge_padding_low: vec![i64::MAX],
        edge_padding_high: vec![1],
        interior_padding: vec![0],
    });
    assert!(infer_output_shapes(&overflowing_edge_pad, &[&symbolic_shape]).is_err());
}

#[test]
fn shape_arithmetic_overflow_returns_errors_instead_of_wrapping() {
    let huge = vec![DimExpr::Const(usize::MAX), DimExpr::Const(1)];

    let concat = StdTensorOp::Concatenate {
        axis: 0,
        input_count: 2,
    };
    assert!(infer_output_shapes(&concat, &[&huge, &huge]).is_err());

    let pad = StdTensorOp::Pad(PadConfig {
        edge_padding_low: vec![1],
        edge_padding_high: vec![0],
        interior_padding: vec![0],
    });
    assert!(infer_output_shapes(&pad, &[&[DimExpr::Const(usize::MAX)]]).is_err());
}

#[test]
fn dynamic_slice_rejects_the_windows_its_backends_reject() {
    // #2160: `slice_sizes` is a graph-time constant, and the CPU and CUDA
    // backends reject a window whose rank or extent does not fit the operand.
    // The arm used to transcribe `slice_sizes` into the output verbatim, so an
    // invalid window built a graph with wrong output metadata and was only
    // rejected at execution.
    let operand = DimExpr::from_concrete(&[3]);
    let starts = DimExpr::from_concrete(&[1]);

    let rank_mismatch = StdTensorOp::DynamicSlice {
        slice_sizes: vec![2, 2],
    };
    let err = infer_output_shapes(&rank_mismatch, &[&operand, &starts]).unwrap_err();
    assert!(matches!(
        &err,
        Error::Validation {
            phase: ErrorPhase::Compile,
            source: ValidationError::RankMismatch {
                expected: 1,
                actual: 2
            },
            ..
        }
    ));

    let oversize = StdTensorOp::DynamicSlice {
        slice_sizes: vec![4],
    };
    let err = infer_output_shapes(&oversize, &[&operand, &starts]).unwrap_err();
    assert!(matches!(
        &err,
        Error::Validation {
            phase: ErrorPhase::Compile,
            source: ValidationError::ShapeMismatch(_),
            ..
        }
    ));

    // A window that fits is transcribed unchanged.
    let fits = StdTensorOp::DynamicSlice {
        slice_sizes: vec![3],
    };
    assert_eq!(
        infer_output_shapes(&fits, &[&operand, &starts]).unwrap(),
        vec![vec![DimExpr::Const(3)]]
    );

    // A symbolic operand extent defers the bound: nothing rejects a window that
    // may still fit, and the start length waits for the bound tensor too.
    let symbolic = vec![DimExpr::InputDim {
        input_idx: 0,
        axis: 0,
    }];
    let symbolic_starts = vec![DimExpr::InputDim {
        input_idx: 1,
        axis: 0,
    }];
    assert_eq!(
        infer_output_shapes(&oversize, &[&symbolic, &symbolic_starts]).unwrap(),
        vec![vec![DimExpr::Const(4)]]
    );
}

#[test]
fn dynamic_slice_rejects_a_starts_rank_the_backends_reject() {
    let operand = DimExpr::from_concrete(&[3]);
    let op = StdTensorOp::DynamicSlice {
        slice_sizes: vec![2],
    };

    // `starts` is a rank-1 vector; the CPU backend refuses anything else with the
    // same `InvalidArgument`.
    let matrix_starts = DimExpr::from_concrete(&[1, 1]);
    let err = infer_output_shapes(&op, &[&operand, &matrix_starts]).unwrap_err();
    assert!(matches!(
        &err,
        Error::Validation {
            phase: ErrorPhase::Compile,
            source: ValidationError::InvalidArgument {
                argument: "starts",
                ..
            },
            ..
        }
    ));

    // A concrete length that does not match the operand rank is refused too.
    let short_starts = DimExpr::from_concrete(&[0]);
    let err = infer_output_shapes(&op, &[&operand, &short_starts]).unwrap_err();
    assert!(matches!(
        &err,
        Error::Validation {
            phase: ErrorPhase::Compile,
            source: ValidationError::InvalidArgument {
                argument: "starts",
                ..
            },
            ..
        }
    ));
}

#[test]
fn div_binary_op_keeps_integer_dtype() {
    // The rustdoc on `promote_dtype` describes what inference does, so pin the
    // integer-division contract at the entry point `Div` actually uses.
    // Integer `/` stays integer: the spec gives it a `DivisionByZero` domain
    // check, which only makes sense for an integer quotient dtype.
    assert_eq!(
        promote_dtype_for_binary_op(&StdTensorOp::Div, DType::I64, DType::I64),
        DType::I64
    );
    assert_eq!(
        promote_dtype_for_binary_op(&StdTensorOp::Div, DType::I32, DType::I64),
        DType::I64
    );
    assert_eq!(
        promote_dtype_for_binary_op(&StdTensorOp::Div, DType::I64, DType::F64),
        DType::F64
    );
    assert_eq!(
        promote_dtype_for_binary_op(&StdTensorOp::Pow, DType::I64, DType::I64),
        DType::I64
    );
}

#[test]
fn repeated_broadcasts_keep_the_max_expression_flat() {
    // tenferro-rs#2643: a constant extent broadcast against an input-derived
    // one at every step used to double the expression per step.
    let input = DimExpr::InputDim {
        input_idx: 4,
        axis: 0,
    };
    let mut lhs = input.clone();
    let mut rhs = DimExpr::Const(64);
    for _ in 0..64 {
        let next = broadcast_dim(lhs.clone(), rhs.clone()).unwrap();
        lhs = broadcast_dim(next.clone(), DimExpr::Const(64)).unwrap();
        rhs = broadcast_dim(input.clone(), next).unwrap();
    }
    let flat = DimExpr::max(input.clone(), DimExpr::Const(64));
    assert_eq!(lhs, flat);
    assert_eq!(rhs, flat);
    assert_eq!(
        dim_max(
            DimExpr::Const(3),
            DimExpr::max(DimExpr::Const(5), input.clone())
        ),
        DimExpr::max(DimExpr::Const(5), input.clone())
    );
    assert_eq!(
        flat.eval(&[&[], &[], &[], &[], &[64]]).unwrap(),
        dim_max(lhs, rhs)
            .eval(&[&[], &[], &[], &[], &[64]])
            .unwrap()
    );
}
