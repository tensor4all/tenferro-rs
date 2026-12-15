use super::*;
use tenferro_tensor::TensorRead;

#[test]
fn test_gather_1d_indices() {
    let operand = Tensor::from_typed::<f64>(
        TypedTensor::from_vec_col_major(vec![5], vec![10.0, 20.0, 30.0, 40.0, 50.0]).unwrap(),
    );
    let start_indices = Tensor::from_vec_col_major(vec![3, 1], vec![0_i64, 2, 4]).unwrap();

    let out = gather(&operand, &start_indices, &simple_gather_config()).unwrap();

    assert_eq!(out.shape(), &[3]);
    assert_eq!(get_f64(&out, &[0]), 10.0);
    assert_eq!(get_f64(&out, &[1]), 30.0);
    assert_eq!(get_f64(&out, &[2]), 50.0);
}

#[test]
fn test_gather_accepts_i64_indices() {
    let operand = Tensor::from_typed::<f64>(
        TypedTensor::from_vec_col_major(vec![5], vec![10.0, 20.0, 30.0, 40.0, 50.0]).unwrap(),
    );
    let start_indices = Tensor::from_vec_col_major(vec![3, 1], vec![0_i64, 2, 4]).unwrap();

    let out = gather(&operand, &start_indices, &simple_gather_config()).unwrap();

    assert_eq!(start_indices.dtype(), DType::I64);
    assert_eq!(
        start_indices.as_slice::<i64>().unwrap(),
        [0, 2, 4].as_slice()
    );
    assert_eq!(out.shape(), &[3]);
    assert_eq!(get_f64(&out, &[0]), 10.0);
    assert_eq!(get_f64(&out, &[1]), 30.0);
    assert_eq!(get_f64(&out, &[2]), 50.0);
}

#[test]
fn test_gather_with_implicit_index_vector_dim() {
    let operand = Tensor::from_typed::<f64>(
        TypedTensor::from_vec_col_major(vec![5], vec![10.0, 20.0, 30.0, 40.0, 50.0]).unwrap(),
    );
    let start_indices = Tensor::from_vec_col_major(vec![3], vec![4_i64, 1, 0]).unwrap();
    let config = GatherConfig {
        offset_dims: vec![],
        collapsed_slice_dims: vec![0],
        start_index_map: vec![0],
        index_vector_dim: 1,
        slice_sizes: vec![1],
    };

    let out = gather(&operand, &start_indices, &config).unwrap();
    assert_eq!(out.shape(), &[3]);
    assert_eq!(get_f64(&out, &[0]), 50.0);
    assert_eq!(get_f64(&out, &[1]), 20.0);
    assert_eq!(get_f64(&out, &[2]), 10.0);
}

#[test]
fn test_scatter_accepts_i64_indices() {
    let operand = Tensor::from_typed::<f64>(TypedTensor::zeros(vec![3, 3]).unwrap());
    let scatter_indices =
        Tensor::from_vec_col_major(vec![3, 2], vec![0_i64, 1, 2, 0, 1, 2]).unwrap();
    let updates = Tensor::from_typed::<f64>(
        TypedTensor::from_vec_col_major(vec![3], vec![5.0, 6.0, 7.0]).unwrap(),
    );

    let out = scatter(
        &operand,
        &scatter_indices,
        &updates,
        &diagonal_scatter_config(),
    )
    .unwrap();

    assert_eq!(scatter_indices.dtype(), DType::I64);
    assert_eq!(out.shape(), &[3, 3]);
    assert_eq!(get_f64(&out, &[0, 0]), 5.0);
    assert_eq!(get_f64(&out, &[1, 1]), 6.0);
    assert_eq!(get_f64(&out, &[2, 2]), 7.0);
}

#[test]
fn test_scatter_bool_error_lists_supported_data_dtypes() {
    let operand = Tensor::from_typed::<bool>(
        TypedTensor::from_vec_col_major(vec![3, 3], vec![false; 9]).unwrap(),
    );
    let scatter_indices =
        Tensor::from_vec_col_major(vec![3, 2], vec![0_i64, 1, 2, 0, 1, 2]).unwrap();
    let updates = Tensor::from_typed::<bool>(
        TypedTensor::from_vec_col_major(vec![3], vec![true; 3]).unwrap(),
    );

    let error = scatter(
        &operand,
        &scatter_indices,
        &updates,
        &diagonal_scatter_config(),
    )
    .unwrap_err();
    assert!(matches!(
        error,
        crate::Error::Unsupported {
            op: "scatter",
            message,
        } if message == "Bool data tensors are not supported by additive scatter; supported data dtypes: F32/F64/I32/I64/C32/C64"
    ));
}

#[test]
fn test_bool_index_error_lists_supported_index_dtypes() {
    let operand = Tensor::from_typed::<f64>(
        TypedTensor::from_vec_col_major(vec![3], vec![10.0, 20.0, 30.0]).unwrap(),
    );
    let indices = Tensor::from_typed::<bool>(
        TypedTensor::from_vec_col_major(vec![1, 1], vec![true]).unwrap(),
    );

    let error = gather(&operand, &indices, &simple_gather_config()).unwrap_err();
    assert!(matches!(
        error,
        crate::Error::Validation {
            op: "index_tensor",
            source: tenferro_tensor::ValidationError::InvalidArgument {
                argument: "configuration",
                message,
            },
        } if message == "bool index tensors are not supported; supported index dtypes: I32/I64/F32/F64"
    ));
}

#[test]
fn test_scatter_to_diagonal() {
    let operand = Tensor::from_typed::<f64>(TypedTensor::zeros(vec![3, 3]).unwrap());
    let scatter_indices =
        Tensor::from_vec_col_major(vec![3, 2], vec![0_i64, 1, 2, 0, 1, 2]).unwrap();
    let updates = Tensor::from_typed::<f64>(
        TypedTensor::from_vec_col_major(vec![3], vec![5.0, 6.0, 7.0]).unwrap(),
    );

    let out = scatter(
        &operand,
        &scatter_indices,
        &updates,
        &diagonal_scatter_config(),
    )
    .unwrap();

    assert_eq!(out.shape(), &[3, 3]);
    assert_eq!(get_f64(&out, &[0, 0]), 5.0);
    assert_eq!(get_f64(&out, &[1, 1]), 6.0);
    assert_eq!(get_f64(&out, &[2, 2]), 7.0);
    assert_eq!(get_f64(&out, &[1, 0]), 0.0);
    assert_eq!(get_f64(&out, &[0, 2]), 0.0);
}

#[test]
fn test_scatter_clamps_negative_and_out_of_bounds_windows() {
    let operand = Tensor::from_typed::<f64>(TypedTensor::zeros(vec![4]).unwrap());
    let scatter_indices = Tensor::from_vec_col_major(vec![3, 1], vec![-1_i64, 2, 4]).unwrap();
    let updates = Tensor::from_typed::<f64>(
        TypedTensor::from_vec_col_major(vec![3], vec![5.0, 6.0, 7.0]).unwrap(),
    );
    let config = ScatterConfig {
        update_window_dims: vec![],
        inserted_window_dims: vec![0],
        scatter_dims_to_operand_dims: vec![0],
        index_vector_dim: 1,
    };

    let out = scatter(&operand, &scatter_indices, &updates, &config).unwrap();
    assert_eq!(out.shape(), &[4]);
    assert_eq!(get_f64(&out, &[0]), 5.0);
    assert_eq!(get_f64(&out, &[1]), 0.0);
    assert_eq!(get_f64(&out, &[2]), 6.0);
    assert_eq!(get_f64(&out, &[3]), 7.0);
}

#[test]
fn test_pad_adds_zero_edges() {
    let input = Tensor::from_typed::<f64>(
        TypedTensor::from_vec_col_major(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap(),
    );
    let config = PadConfig {
        edge_padding_low: vec![1, 1],
        edge_padding_high: vec![1, 1],
        interior_padding: vec![0, 0],
    };

    let out = pad(&input, &config).unwrap();

    assert_eq!(out.shape(), &[4, 5]);
    assert_eq!(get_f64(&out, &[1, 1]), 1.0);
    assert_eq!(get_f64(&out, &[2, 1]), 2.0);
    assert_eq!(get_f64(&out, &[1, 2]), 3.0);
    assert_eq!(get_f64(&out, &[2, 3]), 6.0);
    assert_eq!(get_f64(&out, &[0, 0]), 0.0);
    assert_eq!(get_f64(&out, &[3, 4]), 0.0);
}

#[test]
fn test_pad_with_interior_spacing() {
    let input = Tensor::from_typed::<f64>(
        TypedTensor::from_vec_col_major(vec![2], vec![1.0, 2.0]).unwrap(),
    );
    let config = PadConfig {
        edge_padding_low: vec![1],
        edge_padding_high: vec![1],
        interior_padding: vec![1],
    };

    let out = pad(&input, &config).unwrap();
    assert_eq!(out.shape(), &[5]);
    assert_eq!(get_f64(&out, &[0]), 0.0);
    assert_eq!(get_f64(&out, &[1]), 1.0);
    assert_eq!(get_f64(&out, &[2]), 0.0);
    assert_eq!(get_f64(&out, &[3]), 2.0);
    assert_eq!(get_f64(&out, &[4]), 0.0);
}

#[test]
fn test_dynamic_slice_clamps_starts() {
    let input = Tensor::from_typed::<f64>(
        TypedTensor::from_vec_col_major(
            vec![4, 4],
            vec![
                1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0,
                16.0,
            ],
        )
        .unwrap(),
    );
    let starts = Tensor::from_vec_col_major(vec![2], vec![2_i64, 3]).unwrap();

    let out = dynamic_slice(&input, &starts, &[2, 2]).unwrap();

    assert_eq!(out.shape(), &[2, 2]);
    assert_eq!(get_f64(&out, &[0, 0]), 11.0);
    assert_eq!(get_f64(&out, &[1, 0]), 12.0);
    assert_eq!(get_f64(&out, &[0, 1]), 15.0);
    assert_eq!(get_f64(&out, &[1, 1]), 16.0);
}

#[test]
fn test_dynamic_slice_accepts_i64_starts() {
    let input = Tensor::from_typed::<f64>(
        TypedTensor::from_vec_col_major(
            vec![4, 4],
            vec![
                1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0,
                16.0,
            ],
        )
        .unwrap(),
    );
    let starts = Tensor::from_vec_col_major(vec![2], vec![2_i64, 3]).unwrap();

    let out = dynamic_slice(&input, &starts, &[2, 2]).unwrap();

    assert_eq!(starts.dtype(), DType::I64);
    assert_eq!(out.shape(), &[2, 2]);
    assert_eq!(get_f64(&out, &[0, 0]), 11.0);
    assert_eq!(get_f64(&out, &[1, 0]), 12.0);
    assert_eq!(get_f64(&out, &[0, 1]), 15.0);
    assert_eq!(get_f64(&out, &[1, 1]), 16.0);
}

#[test]
fn test_dynamic_update_slice_clamps_starts() {
    let operand = Tensor::from_typed::<f64>(
        TypedTensor::from_vec_col_major(vec![5], vec![10.0, 11.0, 12.0, 13.0, 14.0]).unwrap(),
    );
    let update = Tensor::from_typed::<f64>(
        TypedTensor::from_vec_col_major(vec![3], vec![1.0, 2.0, 3.0]).unwrap(),
    );
    let starts = Tensor::from_vec_col_major(vec![1], vec![4_i64]).unwrap();

    let out = dynamic_update_slice(&operand, &update, &starts).unwrap();

    assert_eq!(out.shape(), &[5]);
    assert_eq!(out.as_slice::<f64>().unwrap(), &[10.0, 11.0, 1.0, 2.0, 3.0]);
}

#[test]
fn test_slice_concatenate_and_reverse_edge_cases() {
    let input = Tensor::from_typed::<f64>(
        TypedTensor::from_vec_col_major(
            vec![4, 3],
            vec![
                1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
            ],
        )
        .unwrap(),
    );
    let config = SliceConfig {
        starts: vec![0, 0],
        limits: vec![4, 3],
        strides: vec![2, 2],
    };
    let mut backend = crate::CpuEngine::serial();
    let sliced = crate::test_support::on_engine(&mut backend, |__s| {
        __s.slice_read(TensorRead::from_tensor(&input), &config)
    })
    .unwrap()
    .unwrap();
    assert_eq!(sliced.shape(), &[2, 2]);
    assert_eq!(get_f64(&sliced, &[0, 0]), 1.0);
    assert_eq!(get_f64(&sliced, &[1, 0]), 3.0);
    assert_eq!(get_f64(&sliced, &[0, 1]), 9.0);
    assert_eq!(get_f64(&sliced, &[1, 1]), 11.0);

    let a = Tensor::from_typed::<f64>(
        TypedTensor::from_vec_col_major(vec![2, 1], vec![1.0, 2.0]).unwrap(),
    );
    let b = Tensor::from_typed::<f64>(
        TypedTensor::from_vec_col_major(vec![2, 1], vec![3.0, 4.0]).unwrap(),
    );
    let c = Tensor::from_typed::<f64>(
        TypedTensor::from_vec_col_major(vec![2, 1], vec![5.0, 6.0]).unwrap(),
    );
    let concatenated = crate::test_support::on_engine(&mut backend, |__s| {
        __s.concatenate_read(
            &[
                TensorRead::from_tensor(&a),
                TensorRead::from_tensor(&b),
                TensorRead::from_tensor(&c),
            ],
            1,
        )
    })
    .unwrap()
    .unwrap();
    assert_eq!(concatenated.shape(), &[2, 3]);
    assert_eq!(get_f64(&concatenated, &[0, 0]), 1.0);
    assert_eq!(get_f64(&concatenated, &[1, 1]), 4.0);
    assert_eq!(get_f64(&concatenated, &[0, 2]), 5.0);

    let reversed = crate::test_support::on_engine(&mut backend, |__s| {
        __s.reverse_read(TensorRead::from_tensor(&input), &[0, 1])
    })
    .unwrap()
    .unwrap();
    assert_eq!(reversed.shape(), &[4, 3]);
    assert_eq!(get_f64(&reversed, &[0, 0]), 12.0);
    assert_eq!(get_f64(&reversed, &[3, 2]), 1.0);
}

#[test]
fn test_convert_entry_widens_owned_and_offset_operands() {
    let input = Tensor::from_typed::<f32>(
        TypedTensor::from_vec_col_major(vec![2], vec![1.25_f32, -2.5_f32]).unwrap(),
    );
    let mut backend = crate::CpuEngine::serial();

    let output = crate::test_support::on_engine(&mut backend, |__s| {
        __s.convert_read(TensorRead::from_tensor(&input), DType::F64)
    })
    .unwrap()
    .unwrap();

    assert_eq!(output.shape(), &[2]);
    assert_eq!(output.dtype(), DType::F64);
    assert_eq!(get_f64(&output, &[0]), 1.25);
    assert_eq!(get_f64(&output, &[1]), -2.5);

    // The same values one element into a larger buffer: the checked entry reads the offset
    // operand's own layout instead of gathering it first.
    let buffer = [9.0_f32, 1.25, -2.5, 9.0];
    let read = TensorRead::from_view(TensorView::F32(
        TypedTensorView::from_slice(vec![2], vec![1], 1, &buffer).unwrap(),
    ));
    let output = crate::test_support::on_engine(&mut backend, |__s| {
        __s.convert_read(read.clone(), DType::F64)
    })
    .unwrap()
    .unwrap();
    assert_eq!(output.as_slice::<f64>().unwrap(), &[1.25, -2.5]);
}

#[test]
fn test_convert_entry_rejects_lossy_dtype_projection() {
    let input = Tensor::from_typed::<f64>(
        TypedTensor::from_vec_col_major(vec![2], vec![1.25_f64, -2.5_f64]).unwrap(),
    );
    let mut backend = crate::CpuEngine::serial();

    let err = crate::test_support::on_engine(&mut backend, |__s| {
        __s.convert_read(TensorRead::from_tensor(&input), DType::I32)
    })
    .unwrap()
    .unwrap_err();

    assert!(matches!(
        err,
        crate::Error::UnsupportedDTypeConversion {
            op: "convert",
            from: DType::F64,
            to: DType::I32,
            ..
        }
    ));
}

#[test]
fn test_backend_cast_supports_real_complex_and_precision_changes() {
    let mut backend = crate::CpuEngine::serial();
    let f32_input = Tensor::from_typed::<f32>(
        TypedTensor::from_vec_col_major(vec![2], vec![1.25_f32, -2.5_f32]).unwrap(),
    );
    let f64_input = Tensor::from_typed::<f64>(
        TypedTensor::from_vec_col_major(vec![2], vec![1.25_f64, -2.5_f64]).unwrap(),
    );
    let i64_input = Tensor::from_typed::<i64>(
        TypedTensor::from_vec_col_major(vec![2], vec![1_i64, -2_i64]).unwrap(),
    );
    let c32_input = Tensor::from_typed::<tenferro_tensor::Complex32>(
        TypedTensor::from_vec_col_major(
            vec![2],
            vec![Complex32::new(1.25, -0.5), Complex32::new(-2.5, 4.0)],
        )
        .unwrap(),
    );
    let c64_input = Tensor::from_typed::<tenferro_tensor::Complex64>(
        TypedTensor::from_vec_col_major(
            vec![2],
            vec![Complex64::new(1.25, -0.5), Complex64::new(-2.5, 4.0)],
        )
        .unwrap(),
    );

    let cases = [
        (&f32_input, DType::F32),
        (&f32_input, DType::F64),
        (&f32_input, DType::I64),
        (&f32_input, DType::C32),
        (&f32_input, DType::C64),
        (&f64_input, DType::F32),
        (&f64_input, DType::F64),
        (&f64_input, DType::I64),
        (&f64_input, DType::C32),
        (&f64_input, DType::C64),
        (&i64_input, DType::F32),
        (&i64_input, DType::F64),
        (&i64_input, DType::I64),
        (&i64_input, DType::C32),
        (&i64_input, DType::C64),
        (&c32_input, DType::F32),
        (&c32_input, DType::F64),
        (&c32_input, DType::I64),
        (&c32_input, DType::C32),
        (&c32_input, DType::C64),
        (&c64_input, DType::F32),
        (&c64_input, DType::F64),
        (&c64_input, DType::I64),
        (&c64_input, DType::C32),
        (&c64_input, DType::C64),
    ];

    for (input, to) in cases {
        let output = crate::test_support::on_engine(&mut backend, |__s| {
            __s.cast_read(TensorRead::from_tensor(input), to)
        })
        .unwrap()
        .unwrap();
        assert_eq!(output.shape(), &[2]);
        assert_eq!(output.dtype(), to);

        match (input.dtype(), output.dtype()) {
            (DType::F32, DType::F32) => {
                assert_eq!(output.as_slice::<f32>().unwrap(), &[1.25, -2.5])
            }
            (DType::F32, DType::F64) => {
                assert_eq!(output.as_slice::<f64>().unwrap(), &[1.25, -2.5])
            }
            (DType::F32, DType::I64) => assert_eq!(output.as_slice::<i64>().unwrap(), &[1, -2]),
            (DType::F32, DType::C32) => assert_eq!(
                output.as_slice::<Complex32>().unwrap(),
                &[Complex32::new(1.25, 0.0), Complex32::new(-2.5, 0.0)]
            ),
            (DType::F32, DType::C64) => assert_eq!(
                output.as_slice::<Complex64>().unwrap(),
                &[Complex64::new(1.25, 0.0), Complex64::new(-2.5, 0.0)]
            ),
            (DType::F64, DType::F32) => {
                assert_eq!(output.as_slice::<f32>().unwrap(), &[1.25, -2.5])
            }
            (DType::F64, DType::F64) => {
                assert_eq!(output.as_slice::<f64>().unwrap(), &[1.25, -2.5])
            }
            (DType::F64, DType::I64) => assert_eq!(output.as_slice::<i64>().unwrap(), &[1, -2]),
            (DType::F64, DType::C32) => assert_eq!(
                output.as_slice::<Complex32>().unwrap(),
                &[Complex32::new(1.25, 0.0), Complex32::new(-2.5, 0.0)]
            ),
            (DType::F64, DType::C64) => assert_eq!(
                output.as_slice::<Complex64>().unwrap(),
                &[Complex64::new(1.25, 0.0), Complex64::new(-2.5, 0.0)]
            ),
            (DType::I64, DType::F32) => {
                assert_eq!(output.as_slice::<f32>().unwrap(), &[1.0, -2.0])
            }
            (DType::I64, DType::F64) => {
                assert_eq!(output.as_slice::<f64>().unwrap(), &[1.0, -2.0])
            }
            (DType::I64, DType::I64) => assert_eq!(output.as_slice::<i64>().unwrap(), &[1, -2]),
            (DType::I64, DType::C32) => assert_eq!(
                output.as_slice::<Complex32>().unwrap(),
                &[Complex32::new(1.0, 0.0), Complex32::new(-2.0, 0.0)]
            ),
            (DType::I64, DType::C64) => assert_eq!(
                output.as_slice::<Complex64>().unwrap(),
                &[Complex64::new(1.0, 0.0), Complex64::new(-2.0, 0.0)]
            ),
            (DType::C32, DType::F32) => {
                assert_eq!(output.as_slice::<f32>().unwrap(), &[1.25, -2.5])
            }
            (DType::C32, DType::F64) => {
                assert_eq!(output.as_slice::<f64>().unwrap(), &[1.25, -2.5])
            }
            (DType::C32, DType::I64) => assert_eq!(output.as_slice::<i64>().unwrap(), &[1, -2]),
            (DType::C32, DType::C32) => assert_eq!(
                output.as_slice::<Complex32>().unwrap(),
                &[Complex32::new(1.25, -0.5), Complex32::new(-2.5, 4.0)]
            ),
            (DType::C32, DType::C64) => assert_eq!(
                output.as_slice::<Complex64>().unwrap(),
                &[Complex64::new(1.25, -0.5), Complex64::new(-2.5, 4.0)]
            ),
            (DType::C64, DType::F32) => {
                assert_eq!(output.as_slice::<f32>().unwrap(), &[1.25, -2.5])
            }
            (DType::C64, DType::F64) => {
                assert_eq!(output.as_slice::<f64>().unwrap(), &[1.25, -2.5])
            }
            (DType::C64, DType::I64) => assert_eq!(output.as_slice::<i64>().unwrap(), &[1, -2]),
            (DType::C64, DType::C32) => assert_eq!(
                output.as_slice::<Complex32>().unwrap(),
                &[Complex32::new(1.25, -0.5), Complex32::new(-2.5, 4.0)]
            ),
            (DType::C64, DType::C64) => assert_eq!(
                output.as_slice::<Complex64>().unwrap(),
                &[Complex64::new(1.25, -0.5), Complex64::new(-2.5, 4.0)]
            ),
            _ => unreachable!("unexpected conversion case"),
        }
    }
}

#[test]
fn test_backend_cast_rejects_nonfinite_or_out_of_range_float_to_int_values() {
    let mut backend = crate::CpuEngine::serial();

    let f64_bad = Tensor::from_typed::<f64>(
        TypedTensor::from_vec_col_major(
            vec![4],
            vec![
                f64::NAN,
                f64::INFINITY,
                f64::NEG_INFINITY,
                i32::MAX as f64 + 1.0,
            ],
        )
        .unwrap(),
    );
    let err = crate::test_support::on_engine(&mut backend, |__s| {
        __s.cast_read(TensorRead::from_tensor(&f64_bad), DType::I32)
    })
    .unwrap()
    .unwrap_err();
    assert!(matches!(
        err,
        crate::Error::Validation {
            op: "cast",
            source: tenferro_tensor::ValidationError::InvalidArgument {
                argument: "value",
                message,
            },
        } if message.contains("finite") || message.contains("out of i32 range")
    ));

    let f32_bad = Tensor::from_typed::<f32>(
        TypedTensor::from_vec_col_major(vec![1], vec![i64::MAX as f32]).unwrap(),
    );
    let err = crate::test_support::on_engine(&mut backend, |__s| {
        __s.cast_read(TensorRead::from_tensor(&f32_bad), DType::I64)
    })
    .unwrap()
    .unwrap_err();
    assert!(matches!(
        err,
        crate::Error::Validation {
            op: "cast",
            source,
        } if source.to_string().contains("out of i64 range")
    ));

    let c64_bad = Tensor::from_typed::<tenferro_tensor::Complex64>(
        TypedTensor::from_vec_col_major(vec![1], vec![Complex64::new(f64::INFINITY, 0.0)]).unwrap(),
    );
    let err = crate::test_support::on_engine(&mut backend, |__s| {
        __s.cast_read(TensorRead::from_tensor(&c64_bad), DType::I64)
    })
    .unwrap()
    .unwrap_err();
    assert!(matches!(
        err,
        crate::Error::Validation {
            op: "cast",
            source,
        } if source.to_string().contains("finite")
    ));
}

#[test]
fn test_cpu_supports_i32_and_bool_structural_paths() {
    let mut backend = crate::CpuEngine::serial();

    let i32_tensor = Tensor::from_vec_col_major(vec![2], vec![-1_i32, 0]).unwrap();
    let i32_as_bool = crate::test_support::on_engine(&mut backend, |__s| {
        __s.cast_read(TensorRead::from_tensor(&i32_tensor), DType::Bool)
    })
    .unwrap()
    .unwrap();
    assert_eq!(i32_as_bool.as_slice::<bool>().unwrap(), &[true, false]);

    let bool_tensor = Tensor::from_vec_col_major(vec![2], vec![true, false]).unwrap();
    let bool_as_i64 = crate::test_support::on_engine(&mut backend, |__s| {
        __s.convert_read(TensorRead::from_tensor(&bool_tensor), DType::I64)
    })
    .unwrap()
    .unwrap();
    assert_eq!(bool_as_i64.as_slice::<i64>().unwrap(), &[1, 0]);

    let bool_matrix =
        Tensor::from_vec_col_major(vec![2, 3], vec![true, false, false, true, true, false])
            .unwrap();
    let transposed = transpose(&bool_matrix, &[1, 0]).unwrap();
    assert_eq!(transposed.shape(), &[3, 2]);
    assert_eq!(
        transposed.as_slice::<bool>().unwrap(),
        &[true, false, true, false, true, false]
    );

    let padded = pad(
        &bool_tensor,
        &PadConfig {
            edge_padding_low: vec![1],
            edge_padding_high: vec![1],
            interior_padding: vec![0],
        },
    )
    .unwrap();
    assert_eq!(
        padded.as_slice::<bool>().unwrap(),
        &[false, true, false, false]
    );

    let starts = Tensor::from_vec_col_major(vec![1], vec![1_i32]).unwrap();
    let sliced = dynamic_slice(
        &Tensor::from_vec_col_major(vec![3], vec![true, false, true]).unwrap(),
        &starts,
        &[2],
    )
    .unwrap();
    assert_eq!(sliced.as_slice::<bool>().unwrap(), &[false, true]);

    let upper = triu(
        &Tensor::from_vec_col_major(vec![2, 2], vec![true, true, false, true]).unwrap(),
        0,
    )
    .unwrap();
    assert_eq!(
        upper.as_slice::<bool>().unwrap(),
        &[true, false, false, true]
    );

    let i32_sum = reduce_sum(
        &Tensor::from_vec_col_major(vec![2, 2], vec![1_i32, 2, 3, 4]).unwrap(),
        &[0],
        strided_kernel::Exec::serial(),
    )
    .unwrap();
    assert_eq!(i32_sum.as_slice::<i32>().unwrap(), &[3, 7]);
}

#[test]
fn test_backend_default_and_buffer_pool_len() {
    let backend = crate::CpuEngine::serial();
    assert!(backend.num_threads() >= 1);
    assert_eq!(backend.buffer_pool_len(), 0);
}

#[test]
fn test_backend_buffer_pool_controls_report_and_update_limits() {
    let mut backend = CpuEngine::serial();
    backend.set_buffer_pool_limit_bytes(64);

    assert_eq!(backend.num_threads(), 1);
    assert_eq!(backend.buffer_pool_limit_bytes(), 64);
    assert_eq!(backend.buffer_pool_len(), 0);
    let stats = backend.buffer_pool_stats();
    assert_eq!(stats.buffers, 0);
    assert_eq!(stats.capacity_bytes, 0);
    let cache_stats = backend.buffer_pool_cache_stats();
    assert_eq!(cache_stats.entries, 0);
    assert_eq!(cache_stats.retained_bytes, 0);

    backend.set_buffer_pool_limit_bytes(0);
    assert_eq!(backend.buffer_pool_limit_bytes(), 0);
    backend.reset_buffer_pool();
    assert_eq!(backend.buffer_pool_len(), 0);
}

#[test]
fn test_backend_mul_neg_conj_dispatch() {
    let a = Tensor::from_typed::<f64>(
        TypedTensor::from_vec_col_major(vec![2], vec![1.0, -2.0]).unwrap(),
    );
    let b = Tensor::from_typed::<f64>(
        TypedTensor::from_vec_col_major(vec![2], vec![3.0, 4.0]).unwrap(),
    );
    let c = Tensor::from_typed::<tenferro_tensor::Complex64>(
        TypedTensor::from_vec_col_major(
            vec![2],
            vec![Complex64::new(1.0, 2.0), Complex64::new(-3.0, 0.5)],
        )
        .unwrap(),
    );
    let mut backend = crate::CpuEngine::serial();

    let prod = crate::test_support::on_engine(&mut backend, |__s| {
        __s.mul_read(TensorRead::from_tensor(&a), TensorRead::from_tensor(&b))
    })
    .unwrap()
    .unwrap();
    assert_eq!(get_f64(&prod, &[0]), 3.0);
    assert_eq!(get_f64(&prod, &[1]), -8.0);

    let negated = crate::test_support::on_engine(&mut backend, |__s| {
        __s.neg_read(TensorRead::from_tensor(&a))
    })
    .unwrap()
    .unwrap();
    assert_eq!(get_f64(&negated, &[0]), -1.0);
    assert_eq!(get_f64(&negated, &[1]), 2.0);

    let conjugated = crate::test_support::on_engine(&mut backend, |__s| {
        __s.conj_read(TensorRead::from_tensor(&c))
    })
    .unwrap()
    .unwrap();
    assert_c64_close(get_c64(&conjugated, &[0]), Complex64::new(1.0, -2.0));
    assert_c64_close(get_c64(&conjugated, &[1]), Complex64::new(-3.0, -0.5));
}

#[test]
fn test_backend_structural_ops_dispatch() {
    let mut backend = crate::CpuEngine::serial();
    let a = Tensor::from_typed::<f64>(
        TypedTensor::from_vec_col_major(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]).unwrap(),
    );

    let scalar =
        Tensor::from_typed::<f64>(TypedTensor::from_vec_col_major(vec![], vec![5.0]).unwrap());
    let broadcast = crate::test_support::on_engine(&mut backend, |__s| {
        __s.broadcast_in_dim_read(TensorRead::from_tensor(&scalar), &[2, 2], &[])
    })
    .unwrap()
    .unwrap();
    assert_eq!(broadcast.shape(), &[2, 2]);
    assert_eq!(get_f64(&broadcast, &[0, 0]), 5.0);
    assert_eq!(get_f64(&broadcast, &[1, 1]), 5.0);

    let diag = crate::test_support::on_engine(&mut backend, |__s| {
        __s.extract_diagonal_read(TensorRead::from_tensor(&a), 0, 1)
    })
    .unwrap()
    .unwrap();
    assert_eq!(diag.shape(), &[2]);
    assert_eq!(get_f64(&diag, &[0]), 1.0);
    assert_eq!(get_f64(&diag, &[1]), 4.0);

    let d = Tensor::from_typed::<f64>(
        TypedTensor::from_vec_col_major(vec![2], vec![10.0, 20.0]).unwrap(),
    );
    let embedded = crate::test_support::on_engine(&mut backend, |__s| {
        __s.embed_diagonal_read(TensorRead::from_tensor(&d), 0, 1)
    })
    .unwrap()
    .unwrap();
    assert_eq!(embedded.shape(), &[2, 2]);
    assert_eq!(get_f64(&embedded, &[0, 0]), 10.0);
    assert_eq!(get_f64(&embedded, &[1, 1]), 20.0);

    let tril_result = crate::test_support::on_engine(&mut backend, |__s| {
        __s.tril_read(TensorRead::from_tensor(&a), 0)
    })
    .unwrap()
    .unwrap();
    assert_eq!(tril_result.shape(), &[2, 2]);
    assert_eq!(get_f64(&tril_result, &[0, 1]), 0.0);

    let triu_result = crate::test_support::on_engine(&mut backend, |__s| {
        __s.triu_read(TensorRead::from_tensor(&a), 0)
    })
    .unwrap()
    .unwrap();
    assert_eq!(triu_result.shape(), &[2, 2]);
    assert_eq!(get_f64(&triu_result, &[1, 0]), 0.0);

    let summed = crate::test_support::on_engine(&mut backend, |__s| {
        __s.reduce_sum_read(TensorRead::from_tensor(&a), &[0])
    })
    .unwrap()
    .unwrap();
    assert_eq!(summed.shape(), &[2]);
    assert_eq!(get_f64(&summed, &[0]), 3.0);
    assert_eq!(get_f64(&summed, &[1]), 7.0);
}

#[test]
fn test_backend_dot_general_f32_c32_and_dtype_mismatch() {
    let mut backend = crate::CpuEngine::serial();
    let config = DotGeneralConfig {
        lhs_contracting_dims: [1].as_slice().into(),
        rhs_contracting_dims: [0].as_slice().into(),
        lhs_batch_dims: [].as_slice().into(),
        rhs_batch_dims: [].as_slice().into(),
    };

    let a_f32 = Tensor::from_typed::<f32>(
        TypedTensor::from_vec_col_major(vec![1, 2], vec![1.0f32, 2.0]).unwrap(),
    );
    let b_f32 = Tensor::from_typed::<f32>(
        TypedTensor::from_vec_col_major(vec![2, 1], vec![3.0f32, 4.0]).unwrap(),
    );
    let out_f32 = crate::test_support::on_engine(&mut backend, |__s| {
        __s.dot_general_read(
            TensorRead::from_tensor(&a_f32),
            TensorRead::from_tensor(&b_f32),
            &config,
        )
    })
    .unwrap()
    .unwrap();
    assert_eq!(out_f32.shape(), &[1, 1]);

    let a_c32 = Tensor::from_typed::<tenferro_tensor::Complex32>(
        TypedTensor::from_vec_col_major(
            vec![1, 2],
            vec![Complex32::new(1.0, 0.0), Complex32::new(2.0, 0.0)],
        )
        .unwrap(),
    );
    let b_c32 = Tensor::from_typed::<tenferro_tensor::Complex32>(
        TypedTensor::from_vec_col_major(
            vec![2, 1],
            vec![Complex32::new(3.0, 0.0), Complex32::new(4.0, 0.0)],
        )
        .unwrap(),
    );
    let out_c32 = crate::test_support::on_engine(&mut backend, |__s| {
        __s.dot_general_read(
            TensorRead::from_tensor(&a_c32),
            TensorRead::from_tensor(&b_c32),
            &config,
        )
    })
    .unwrap()
    .unwrap();
    assert_eq!(out_c32.shape(), &[1, 1]);

    let f64_t = Tensor::from_typed::<f64>(
        TypedTensor::from_vec_col_major(vec![2], vec![1.0, 2.0]).unwrap(),
    );
    let f32_t = Tensor::from_typed::<f32>(
        TypedTensor::from_vec_col_major(vec![2], vec![1.0f32, 2.0]).unwrap(),
    );
    let err = crate::test_support::on_engine(&mut backend, |__s| {
        __s.dot_general_read(
            TensorRead::from_tensor(&f64_t),
            TensorRead::from_tensor(&f32_t),
            &config,
        )
    })
    .unwrap()
    .unwrap_err();
    assert!(matches!(
        err,
        crate::Error::Validation {
            op: "dot_general",
            source: tenferro_tensor::ValidationError::DTypeMismatch { .. },
        }
    ));
}

#[test]
fn test_backend_gather_scatter_dynamic_slice_dispatch() {
    let mut backend = crate::CpuEngine::serial();

    let operand = Tensor::from_typed::<f64>(
        TypedTensor::from_vec_col_major(vec![5], vec![10.0, 20.0, 30.0, 40.0, 50.0]).unwrap(),
    );
    let start_indices = Tensor::from_vec_col_major(vec![3, 1], vec![0_i64, 2, 4]).unwrap();
    let gathered = crate::test_support::on_engine(&mut backend, |__s| {
        __s.gather_read(
            TensorRead::from_tensor(&operand),
            TensorRead::from_tensor(&start_indices),
            &simple_gather_config(),
        )
    })
    .unwrap()
    .unwrap();
    assert_eq!(gathered.shape(), &[3]);
    assert_eq!(get_f64(&gathered, &[0]), 10.0);
    assert_eq!(get_f64(&gathered, &[2]), 50.0);

    let operand = Tensor::from_typed::<f64>(TypedTensor::zeros(vec![3, 3]).unwrap());
    let scatter_indices =
        Tensor::from_vec_col_major(vec![3, 2], vec![0_i64, 1, 2, 0, 1, 2]).unwrap();
    let updates = Tensor::from_typed::<f64>(
        TypedTensor::from_vec_col_major(vec![3], vec![5.0, 6.0, 7.0]).unwrap(),
    );
    let scattered = crate::test_support::on_engine(&mut backend, |__s| {
        __s.scatter_read(
            TensorRead::from_tensor(&operand),
            TensorRead::from_tensor(&scatter_indices),
            TensorRead::from_tensor(&updates),
            &diagonal_scatter_config(),
        )
    })
    .unwrap()
    .unwrap();
    assert_eq!(get_f64(&scattered, &[0, 0]), 5.0);
    assert_eq!(get_f64(&scattered, &[1, 1]), 6.0);
    assert_eq!(get_f64(&scattered, &[2, 2]), 7.0);

    let input = Tensor::from_typed::<f64>(
        TypedTensor::from_vec_col_major(
            vec![4, 4],
            vec![
                1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0,
                16.0,
            ],
        )
        .unwrap(),
    );
    let starts = Tensor::from_vec_col_major(vec![2], vec![2_i64, 3]).unwrap();
    let ds = crate::test_support::on_engine(&mut backend, |__s| {
        __s.dynamic_slice_read(
            TensorRead::from_tensor(&input),
            TensorRead::from_tensor(&starts),
            &[2, 2],
        )
    })
    .unwrap()
    .unwrap();
    assert_eq!(ds.shape(), &[2, 2]);
    assert_eq!(get_f64(&ds, &[0, 0]), 11.0);
    assert_eq!(get_f64(&ds, &[1, 1]), 16.0);
}

#[test]
fn indexed_plan_cache_reuses_public_gather_plan_and_obeys_controls() {
    let mut backend = crate::test_support::cpu_engine(1).unwrap();
    let operand = Tensor::from_typed::<f64>(
        TypedTensor::from_vec_col_major(vec![5], vec![10.0, 20.0, 30.0, 40.0, 50.0]).unwrap(),
    );
    let indices = Tensor::from_vec_col_major(vec![3, 1], vec![0_i64, 2, 4]).unwrap();
    let config = simple_gather_config();

    crate::test_support::on_engine(&mut backend, |__s| {
        __s.gather_read(
            TensorRead::from_tensor(&operand),
            TensorRead::from_tensor(&indices),
            &config,
        )
    })
    .unwrap()
    .unwrap();
    let after_compile = backend.plan_cache().indexed_stats();
    assert_eq!(after_compile.entries, 1);
    assert_eq!(after_compile.hits, 0);
    assert_eq!(after_compile.misses, 1);
    assert!(after_compile.retained_bytes > 0);

    crate::test_support::on_engine(&mut backend, |__s| {
        __s.gather_read(
            TensorRead::from_tensor(&operand),
            TensorRead::from_tensor(&indices),
            &config,
        )
    })
    .unwrap()
    .unwrap();
    let scatter_operand = Tensor::from_typed::<f64>(TypedTensor::zeros(vec![5]).unwrap());
    let updates = Tensor::from_typed::<f64>(
        TypedTensor::from_vec_col_major(vec![3], vec![1.0, 2.0, 3.0]).unwrap(),
    );
    let scatter_config = ScatterConfig {
        update_window_dims: vec![],
        inserted_window_dims: vec![0],
        scatter_dims_to_operand_dims: vec![0],
        index_vector_dim: 1,
    };
    let starts = Tensor::from_vec_col_major(vec![1], vec![1_i64]).unwrap();
    let update = Tensor::from_typed::<f64>(
        TypedTensor::from_vec_col_major(vec![2], vec![7.0, 8.0]).unwrap(),
    );
    for _ in 0..2 {
        crate::test_support::on_engine(&mut backend, |__s| {
            __s.scatter_read(
                TensorRead::from_tensor(&scatter_operand),
                TensorRead::from_tensor(&indices),
                TensorRead::from_tensor(&updates),
                &scatter_config,
            )
        })
        .unwrap()
        .unwrap();
        crate::test_support::on_engine(&mut backend, |__s| {
            __s.dynamic_slice_read(
                TensorRead::from_tensor(&operand),
                TensorRead::from_tensor(&starts),
                &[2],
            )
        })
        .unwrap()
        .unwrap();
        crate::test_support::on_engine(&mut backend, |__s| {
            __s.dynamic_update_slice_read(
                TensorRead::from_tensor(&operand),
                TensorRead::from_tensor(&update),
                TensorRead::from_tensor(&starts),
            )
        })
        .unwrap()
        .unwrap();
    }

    let after_replay = backend.plan_cache().indexed_stats();
    assert_eq!(after_replay.entries, 4);
    assert_eq!(after_replay.hits, 4);
    assert_eq!(after_replay.misses, 4);

    backend
        .plan_cache()
        .set_indexed_limits(crate::IndexedPlanCacheLimits::new(0, 0));
    assert_eq!(backend.plan_cache().indexed_stats().entries, 0);
    backend.plan_cache().clear_indexed();
    assert_eq!(backend.plan_cache().indexed_stats().clears, 1);
}

#[test]
fn indexed_plan_cache_reuses_gather_plan_through_exec_session() {
    let mut backend = crate::test_support::cpu_engine(1).unwrap();
    let operand = Tensor::from_typed::<f64>(
        TypedTensor::from_vec_col_major(vec![5], vec![10.0, 20.0, 30.0, 40.0, 50.0]).unwrap(),
    );
    let indices = Tensor::from_vec_col_major(vec![3, 1], vec![0_i64, 2, 4]).unwrap();
    let config = simple_gather_config();

    crate::test_support::on_engine(&mut backend, |session| {
        session.gather_read(
            TensorRead::from_tensor(&operand),
            TensorRead::from_tensor(&indices),
            &config,
        )?;
        session.gather_read(
            TensorRead::from_tensor(&operand),
            TensorRead::from_tensor(&indices),
            &config,
        )?;
        Ok::<(), crate::Error>(())
    })
    .unwrap()
    .unwrap();

    let stats = backend.plan_cache().indexed_stats();
    assert_eq!(stats.entries, 1);
    assert_eq!(stats.misses, 1);
    assert_eq!(stats.hits, 1);
}

#[test]
fn indexed_plan_cache_limit_snapshots_remain_coherent_across_shared_handles() {
    let backend = crate::test_support::cpu_engine(1).unwrap();
    let writer = backend.plan_cache().clone();
    let reader = backend.plan_cache().clone();
    let start = std::sync::Arc::new(std::sync::Barrier::new(2));
    let writer_start = std::sync::Arc::clone(&start);

    let update = std::thread::spawn(move || {
        writer_start.wait();
        for index in 0..2_000 {
            let limits = if index % 2 == 0 {
                crate::IndexedPlanCacheLimits::new(11, 1_111)
            } else {
                crate::IndexedPlanCacheLimits::new(22, 2_222)
            };
            writer.set_indexed_limits(limits);
        }
    });

    start.wait();
    for _ in 0..2_000 {
        let limits = reader.indexed_limits();
        assert!(
            limits == crate::IndexedPlanCacheLimits::new(11, 1_111)
                || limits == crate::IndexedPlanCacheLimits::new(22, 2_222)
                || limits == crate::IndexedPlanCacheLimits::new(256, 8 * 1024 * 1024),
            "cache limit readers must never observe a mixed configuration"
        );
    }
    update.join().unwrap();
}
