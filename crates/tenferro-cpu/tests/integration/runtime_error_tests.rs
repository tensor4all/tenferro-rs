use std::panic::{catch_unwind, AssertUnwindSafe};

use tenferro_tensor::{
    BackendStorageHandle, DeviceId, DeviceKind, DotGeneralConfig, Error, GpuBackendKind,
    MemoryKind, PadConfig, Placement, ScatterConfig, SliceConfig, StorageBuffer, Tensor,
    TensorDeviceTransfer, TensorRead, TypedTensor, ValidationError,
};

fn f64_tensor(shape: Vec<usize>, data: Vec<f64>) -> Tensor {
    Tensor::from_typed::<f64>(TypedTensor::from_vec_col_major(shape, data).unwrap())
}

fn f32_tensor(shape: Vec<usize>, data: Vec<f32>) -> Tensor {
    Tensor::from_typed::<f32>(TypedTensor::from_vec_col_major(shape, data).unwrap())
}

fn i64_tensor(shape: Vec<usize>, data: Vec<i64>) -> Tensor {
    Tensor::from_typed::<i64>(TypedTensor::from_vec_col_major(shape, data).unwrap())
}

fn source_section<'a>(source: &'a str, start: &str, end: &str) -> &'a str {
    let start = source.find(start).expect("section start should exist");
    let tail = &source[start..];
    let end = tail.find(end).expect("section end should exist");
    &tail[..end]
}

fn backend_f64_tensor(shape: Vec<usize>) -> Tensor {
    let len = shape.iter().product();
    Tensor::from_typed::<f64>(
        TypedTensor::from_buffer_col_major(
            shape,
            StorageBuffer::Backend(Box::new(BackendStorageHandle::<f64>::new_with_len(7, len))),
            Placement {
                memory_kind: MemoryKind::Device,
                device: Some(DeviceId {
                    kind: DeviceKind::Gpu(GpuBackendKind::Cuda),
                    ordinal: 0,
                }),
                cpu_affinity: None,
            },
        )
        .unwrap(),
    )
}

#[test]
fn backend_failure_helper_preserves_op_and_message() {
    let err = Error::backend_failure("custom_op", "device rejected launch");

    assert!(matches!(
        err,
        Error::BackendFailure {
            op: "custom_op",
            ref message,
        } if message == "device rejected launch"
    ));
}

#[test]
fn cpu_device_transfer_rejects_backend_buffers_at_boundary() {
    let mut backend = tenferro_cpu::CpuEngine::serial();
    let tensor = backend_f64_tensor(vec![2]);

    for (actual, expected_op, expected_hint) in [
        (
            backend.download_to_host(TensorRead::from_tensor(&tensor)),
            "CpuEngine::download_to_host",
            "download",
        ),
        (
            backend.upload_host_tensor(TensorRead::from_tensor(&tensor)),
            "CpuEngine::upload_host_tensor",
            "download",
        ),
    ] {
        let err = actual.unwrap_err();
        assert!(matches!(
            err,
            Error::RuntimeState {
                op,
                ref message,
            } if op == expected_op && message.contains(expected_hint)
        ));
    }
}

#[test]
fn cpu_linalg_dispatch_does_not_use_panic_catching_as_error_handling() {
    let backend_dispatch = include_str!("../../src/backend.rs");
    let exec_session_dispatch = include_str!("../../src/exec_session.rs");

    assert!(
        !backend_dispatch.contains("catch_backend_panic"),
        "CpuBackend should return typed errors from linalg helpers instead of catching panics"
    );
    assert!(
        !exec_session_dispatch.contains("catch_backend_panic"),
        "CpuExecSession should return typed errors from linalg helpers instead of catching panics"
    );
    assert!(
        !backend_dispatch.contains("catch_unwind"),
        "CPU backend error handling should not depend on panic unwinding"
    );
}

#[test]
fn cpu_diagonal_pooled_outputs_use_checked_shape_product() {
    let structural = include_str!("../../src/structural.rs");
    let filled_section = source_section(
        structural,
        "fn embed_diagonal_from_view",
        "#[cfg(test)]\npub(crate) fn typed_tril",
    );

    assert!(
        filled_section
            .contains("checked_shape_product(\"embed_diagonal\", \"output shape\", &out_shape)?"),
        "CPU zero/fill pooled output allocation must reject shape-product overflow"
    );
    assert!(
        !filled_section.contains("let len = shape.iter().product();"),
        "CPU zero/fill pooled output allocation must not use unchecked shape.iter().product()"
    );
    assert!(
        filled_section.contains("PooledUninitOutput::<T>::new(buffers, out_shape)?"),
        "CPU fill pooled outputs must use the full-overwrite uninit guard"
    );
    assert!(
        filled_section.contains("strided_kernel::embed_diagonal_view_into_uninit")
            && filled_section.contains("// SAFETY:"),
        "CPU diagonal outputs must use strided full-overwrite before the documented completion handoff"
    );
    assert!(
        !filled_section.contains("acquire_zeroed"),
        "CPU fill pooled outputs must not zero-fill a destination that is fully overwritten"
    );
}

#[test]
fn cpu_reshape_concatenate_scatter_use_checked_boundary_arithmetic_contract() {
    let structural = include_str!("../../src/structural.rs");
    let reshape_section = source_section(
        structural,
        "pub fn typed_reshape",
        "pub(crate) fn typed_broadcast_in_dim",
    );
    assert!(
        reshape_section.contains("checked_shape_product(\"reshape\", \"input shape\","),
        "CPU reshape must check input shape products"
    );
    assert!(
        reshape_section.contains("checked_shape_product(\"reshape\", \"output shape\","),
        "CPU reshape must check output shape products"
    );
    assert!(
        !reshape_section.contains("shape.iter().product"),
        "CPU reshape must not use unchecked shape.iter().product()"
    );

    let indexing = include_str!("../../src/indexing.rs");
    let concat_section = source_section(indexing, "fn typed_concatenate", "fn typed_reverse");
    assert!(
        concat_section.contains("axis_extent = axis_extent.checked_add"),
        "CPU concatenate must check output-axis extent accumulation"
    );
    assert!(
        concat_section.contains("ErasedConcatenatePlan::compile"),
        "CPU concatenate must delegate checked segment prefix arithmetic to strided-kernel"
    );

    let scatter_section = source_section(indexing, "fn typed_scatter", "fn typed_dynamic_slice");
    assert!(
        !source_section(indexing, "fn typed_gather", "fn typed_scatter")
            .contains("let _ = component"),
        "CPU gather validation should not need placeholder assignments for enumerated components"
    );
    assert!(
        !scatter_section.contains("window_fits"),
        "CPU scatter must not keep dead window-fit branches after clamp_window_start validation"
    );
    assert!(
        !scatter_section
            .contains("checked_product(\"scatter\", \"batch shape\", &batch_shape)?.max(1)"),
        "CPU scatter must not force a phantom iteration over zero-size batch domains"
    );
    assert!(
        !scatter_section.contains(
            "checked_product(\"scatter\", \"window update shape\", &window_shape_updates)?.max(1)"
        ),
        "CPU scatter must not force a phantom iteration over zero-size update windows"
    );
}

#[test]
fn cpu_reductions_use_common_empty_axes_validation_helpers() {
    let reduction = include_str!("../../src/reduction.rs");

    for (start, end, empty_check) in [
        (
            "fn reduction_empty_axes_noop",
            "fn reduction_read_empty_axes_noop",
            "axes.is_empty()",
        ),
        (
            "fn reduction_read_empty_axes_noop",
            "fn kernel_dtype",
            "if !axes.is_empty()",
        ),
    ] {
        let section = source_section(reduction, start, end);
        let validate_pos = section
            .find("validate_axes(op, axes, input.shape().len())?;")
            .unwrap_or_else(|| panic!("{start} should validate axes through the common helper"));
        let empty_pos = section
            .find(empty_check)
            .unwrap_or_else(|| panic!("{start} should have an empty-axis fast path"));
        assert!(
            validate_pos < empty_pos,
            "{start} must validate axes before empty-axis fast path"
        );
    }

    for (start, end, helper, op) in [
        (
            "pub(crate) fn reduce_sum",
            "pub(crate) fn reduce_sum_read",
            "reduction_empty_axes_noop",
            "reduce_sum",
        ),
        (
            "pub(crate) fn reduce_sum_read",
            "pub(crate) fn reduce_prod",
            "reduction_read_empty_axes_noop",
            "reduce_sum",
        ),
        (
            "pub(crate) fn reduce_prod",
            "pub(crate) fn reduce_prod_read",
            "reduction_empty_axes_noop",
            "reduce_prod",
        ),
        (
            "pub(crate) fn reduce_prod_read",
            "pub(crate) fn reduce_max(",
            "reduction_read_empty_axes_noop",
            "reduce_prod",
        ),
        (
            "pub(crate) fn reduce_max(",
            "pub(crate) fn reduce_max_read",
            "reduction_empty_axes_noop",
            "reduce_max",
        ),
        (
            "pub(crate) fn reduce_max_read",
            "pub(crate) fn reduce_min(",
            "reduction_read_empty_axes_noop",
            "reduce_max",
        ),
        (
            "pub(crate) fn reduce_min(",
            "pub(crate) fn reduce_min_read",
            "reduction_empty_axes_noop",
            "reduce_min",
        ),
        (
            "pub(crate) fn reduce_min_read",
            "fn typed_reduce_erased<",
            "reduction_read_empty_axes_noop",
            "reduce_min",
        ),
    ] {
        let section = source_section(reduction, start, end);
        let call = if helper == "reduction_read_empty_axes_noop" {
            format!("{helper}(buffers, \"{op}\",")
        } else {
            format!("{helper}(\"{op}\",")
        };
        assert!(
            section.contains(&call),
            "{start} should route empty-axis handling through {helper}"
        );
    }
}

#[test]
fn integer_reductions_record_the_delegated_wrapping_contract() {
    let reduction = include_str!("../../src/reduction.rs");

    for (start, end, operation) in [
        (
            "fn typed_reduce_sum_wrapping",
            "pub(crate) fn typed_reduce_prod",
            "wrapping_add",
        ),
        (
            "fn typed_reduce_prod_wrapping",
            "#[cfg(test)]",
            "wrapping_mul",
        ),
    ] {
        let section = source_section(reduction, start, end);
        assert!(section.contains("// INVARIANT:"));
        assert!(section.contains("pinned strided-kernel"));
        assert!(section.contains(operation));
    }
}

#[test]
fn dot_general_rejects_out_of_bounds_contracting_dim() {
    let lhs = f64_tensor(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]);
    let rhs = f64_tensor(vec![2, 2], vec![5.0, 6.0, 7.0, 8.0]);
    let mut backend = tenferro_cpu::CpuEngine::serial();

    let err = crate::run(&mut backend, |__s| {
        __s.dot_general_read(
            TensorRead::from_tensor(&lhs),
            TensorRead::from_tensor(&rhs),
            &DotGeneralConfig {
                lhs_contracting_dims: [2].as_slice().into(),
                rhs_contracting_dims: [0].as_slice().into(),
                lhs_batch_dims: [].as_slice().into(),
                rhs_batch_dims: [].as_slice().into(),
            },
        )
    })
    .unwrap()
    .unwrap_err();

    assert!(matches!(
        err,
        Error::Validation {
            op: "dot_general",
            source: ValidationError::AxisOutOfBounds { axis: 2, rank: 2 },
        }
    ));
}

#[test]
fn add_rejects_shape_mismatch() {
    let lhs = f64_tensor(vec![2], vec![1.0, 2.0]);
    let rhs = f64_tensor(vec![3], vec![3.0, 4.0, 5.0]);
    let mut backend = tenferro_cpu::CpuEngine::serial();

    let err = crate::run(&mut backend, |__s| {
        __s.add_read(TensorRead::from_tensor(&lhs), TensorRead::from_tensor(&rhs))
    })
    .unwrap()
    .unwrap_err();

    assert!(matches!(
        err,
        Error::Validation {
            op: "add",
            source: ValidationError::ShapeMismatch(_),
        }
    ));
}

#[test]
fn cpu_backend_rejects_backend_buffers_without_panicking() {
    let lhs = backend_f64_tensor(vec![2]);
    let rhs = f64_tensor(vec![2], vec![3.0, 4.0]);
    let mut backend = tenferro_cpu::CpuEngine::serial();

    let result = catch_unwind(AssertUnwindSafe(|| {
        crate::run(&mut backend, |__s| {
            __s.add_read(TensorRead::from_tensor(&lhs), TensorRead::from_tensor(&rhs))
        })
        .unwrap()
    }));

    assert!(result.is_ok(), "CPU backend should return Err, not panic");
    let err = result.unwrap().unwrap_err();
    assert!(matches!(err, Error::RuntimeState { op: "add", .. }));
    assert!(err.to_string().contains("download to host"));
}

#[test]
fn transpose_returns_error_instead_of_panicking() {
    let input = f64_tensor(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]);
    let mut backend = tenferro_cpu::CpuEngine::serial();

    let result = catch_unwind(AssertUnwindSafe(|| {
        crate::run(&mut backend, |__s| {
            __s.transpose_read(TensorRead::from_tensor(&input), &[0])
        })
        .unwrap()
    }));

    assert!(result.is_ok(), "transpose should return Err, not panic");
    let err = result.unwrap().unwrap_err();
    assert!(matches!(
        err,
        Error::BackendFailure {
            op: "transpose",
            ..
        } | Error::Validation {
            op: "transpose",
            ..
        }
    ));
}

#[test]
fn reshape_returns_error_instead_of_panicking() {
    let input = f64_tensor(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]);
    let mut backend = tenferro_cpu::CpuEngine::serial();

    let result = catch_unwind(AssertUnwindSafe(|| {
        crate::run(&mut backend, |__s| {
            __s.reshape_read(TensorRead::from_tensor(&input), &[3])
        })
        .unwrap()
    }));

    assert!(result.is_ok(), "reshape should return Err, not panic");
    let err = result.unwrap().unwrap_err();
    assert!(matches!(
        err,
        Error::BackendFailure { op: "reshape", .. } | Error::Validation { op: "reshape", .. }
    ));
}

#[test]
fn pow_returns_error_on_shape_mismatch_instead_of_panicking() {
    let lhs = f64_tensor(vec![2], vec![1.0, 2.0]);
    let rhs = f64_tensor(vec![1], vec![3.0]);
    let mut backend = tenferro_cpu::CpuEngine::serial();

    let result = catch_unwind(AssertUnwindSafe(|| {
        crate::run(&mut backend, |__s| {
            __s.pow_read(TensorRead::from_tensor(&lhs), TensorRead::from_tensor(&rhs))
        })
        .unwrap()
    }));

    assert!(result.is_ok(), "pow should return Err, not panic");
    let err = result.unwrap().unwrap_err();
    assert!(matches!(
        err,
        Error::Validation { op: "pow", .. } | Error::BackendFailure { op: "pow", .. }
    ));
}

#[test]
fn slice_returns_error_instead_of_panicking() {
    let input = f64_tensor(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]);
    let mut backend = tenferro_cpu::CpuEngine::serial();
    let config = SliceConfig {
        starts: vec![0],
        limits: vec![2],
        strides: vec![1],
    };

    let result = catch_unwind(AssertUnwindSafe(|| {
        crate::run(&mut backend, |__s| {
            __s.slice_read(tenferro_tensor::TensorRead::from_tensor(&input), &config)
        })
        .unwrap()
    }));

    assert!(result.is_ok(), "slice should return Err, not panic");
    let err = result.unwrap().unwrap_err();
    assert!(matches!(
        err,
        Error::BackendFailure { op: "slice", .. } | Error::Validation { op: "slice", .. }
    ));
}

#[test]
fn pad_returns_error_instead_of_panicking() {
    let input = f64_tensor(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]);
    let mut backend = tenferro_cpu::CpuEngine::serial();
    let config = PadConfig {
        edge_padding_low: vec![0, 0],
        edge_padding_high: vec![0],
        interior_padding: vec![0, 0],
    };

    let result = catch_unwind(AssertUnwindSafe(|| {
        crate::run(&mut backend, |__s| {
            __s.pad_read(tenferro_tensor::TensorRead::from_tensor(&input), &config)
        })
        .unwrap()
    }));

    assert!(result.is_ok(), "pad should return Err, not panic");
    let err = result.unwrap().unwrap_err();
    assert!(matches!(
        err,
        Error::BackendFailure { op: "pad", .. } | Error::Validation { op: "pad", .. }
    ));
}

#[test]
fn concatenate_returns_error_on_empty_inputs() {
    let mut backend = tenferro_cpu::CpuEngine::serial();
    let inputs: Vec<&Tensor> = vec![];

    let result = catch_unwind(AssertUnwindSafe(|| {
        crate::run(&mut backend, |__s| {
            __s.concatenate_read(
                &&inputs
                    .iter()
                    .map(|t| tenferro_tensor::TensorRead::from_tensor(t))
                    .collect::<Vec<_>>(),
                0,
            )
        })
        .unwrap()
    }));

    assert!(result.is_ok(), "concatenate should return Err, not panic");
    let err = result.unwrap().unwrap_err();
    assert!(matches!(
        err,
        Error::Validation {
            op: "concatenate",
            ..
        }
    ));
}

#[test]
fn concatenate_returns_error_on_dtype_mismatch() {
    let mut backend = tenferro_cpu::CpuEngine::serial();
    let a = f64_tensor(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]);
    let b = f32_tensor(vec![2, 2], vec![5.0f32, 6.0, 7.0, 8.0]);

    let result = catch_unwind(AssertUnwindSafe(|| {
        crate::run(&mut backend, |__s| {
            __s.concatenate_read(
                &[
                    tenferro_tensor::TensorRead::from_tensor(&a),
                    tenferro_tensor::TensorRead::from_tensor(&b),
                ],
                0,
            )
        })
        .unwrap()
    }));

    assert!(
        result.is_ok(),
        "concatenate should return Err on dtype mismatch, not panic"
    );
    let err = result.unwrap().unwrap_err();
    assert!(matches!(
        err,
        Error::Validation {
            op: "concatenate",
            source: ValidationError::DTypeMismatch { .. },
        }
    ));
}

#[test]
fn concatenate_returns_error_on_rank_mismatch() {
    let mut backend = tenferro_cpu::CpuEngine::serial();
    let a = f64_tensor(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]);
    let b = f64_tensor(vec![2], vec![5.0, 6.0]);

    let result = catch_unwind(AssertUnwindSafe(|| {
        crate::run(&mut backend, |__s| {
            __s.concatenate_read(
                &[
                    tenferro_tensor::TensorRead::from_tensor(&a),
                    tenferro_tensor::TensorRead::from_tensor(&b),
                ],
                0,
            )
        })
        .unwrap()
    }));

    assert!(
        result.is_ok(),
        "concatenate should return Err on rank mismatch, not panic"
    );
    let err = result.unwrap().unwrap_err();
    assert!(matches!(
        err,
        Error::Validation {
            op: "concatenate",
            source: ValidationError::RankMismatch { .. },
        }
    ));
}

#[test]
fn concatenate_returns_error_on_axis_out_of_bounds() {
    let mut backend = tenferro_cpu::CpuEngine::serial();
    let a = f64_tensor(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]);
    let b = f64_tensor(vec![2, 2], vec![5.0, 6.0, 7.0, 8.0]);

    let result = catch_unwind(AssertUnwindSafe(|| {
        crate::run(&mut backend, |__s| {
            __s.concatenate_read(
                &[
                    tenferro_tensor::TensorRead::from_tensor(&a),
                    tenferro_tensor::TensorRead::from_tensor(&b),
                ],
                5,
            )
        })
        .unwrap()
    }));

    assert!(
        result.is_ok(),
        "concatenate should return Err on axis out of bounds, not panic"
    );
    let err = result.unwrap().unwrap_err();
    assert!(matches!(
        err,
        Error::Validation {
            op: "concatenate",
            source: ValidationError::AxisOutOfBounds { .. },
        }
    ));
}

#[test]
fn concatenate_returns_error_on_shape_mismatch() {
    let mut backend = tenferro_cpu::CpuEngine::serial();
    let a = f64_tensor(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let b = f64_tensor(
        vec![2, 4],
        vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0],
    );

    let result = catch_unwind(AssertUnwindSafe(|| {
        crate::run(&mut backend, |__s| {
            __s.concatenate_read(
                &[
                    tenferro_tensor::TensorRead::from_tensor(&a),
                    tenferro_tensor::TensorRead::from_tensor(&b),
                ],
                0,
            )
        })
        .unwrap()
    }));

    assert!(
        result.is_ok(),
        "concatenate should return Err on shape mismatch, not panic"
    );
    let err = result.unwrap().unwrap_err();
    assert!(matches!(
        err,
        Error::Validation {
            op: "concatenate",
            source: ValidationError::ShapeMismatch(_),
        }
    ));
}

#[test]
fn concatenate_accepts_valid_inputs() {
    let mut backend = tenferro_cpu::CpuEngine::serial();
    let a = f64_tensor(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]);
    let b = f64_tensor(vec![2, 2], vec![5.0, 6.0, 7.0, 8.0]);

    let result = crate::run(&mut backend, |__s| {
        __s.concatenate_read(
            &[
                tenferro_tensor::TensorRead::from_tensor(&a),
                tenferro_tensor::TensorRead::from_tensor(&b),
            ],
            0,
        )
    })
    .unwrap();

    assert!(result.is_ok());
    let out = result.unwrap();
    assert_eq!(out.shape(), &[4, 2]);
}

#[test]
fn scatter_negative_start_indices_clamp_like_dynamic_slice() {
    let mut backend = tenferro_cpu::CpuEngine::serial();
    let operand = f64_tensor(vec![3], vec![0.0, 0.0, 0.0]);
    let scatter_indices = i64_tensor(vec![1], vec![-1]);
    let updates = f64_tensor(vec![1], vec![5.0]);
    let config = ScatterConfig {
        update_window_dims: vec![],
        inserted_window_dims: vec![0],
        scatter_dims_to_operand_dims: vec![0],
        index_vector_dim: 1,
    };

    let out = crate::run(&mut backend, |__s| {
        __s.scatter_read(
            tenferro_tensor::TensorRead::from_tensor(&operand),
            tenferro_tensor::TensorRead::from_tensor(&scatter_indices),
            tenferro_tensor::TensorRead::from_tensor(&updates),
            &config,
        )
    })
    .unwrap()
    .unwrap();

    assert_eq!(
        out.as_typed::<f64>()
            .expect("unexpected output dtype")
            .host_data()
            .unwrap(),
        &[5.0, 0.0, 0.0]
    );
}
