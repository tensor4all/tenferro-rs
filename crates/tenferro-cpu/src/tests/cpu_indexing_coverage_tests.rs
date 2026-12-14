use num_complex::{Complex32, Complex64};

use crate::{dynamic_slice, gather, pad, scatter};
use tenferro_tensor::TensorRead;
use tenferro_tensor::{DotGeneralConfig, GatherConfig, PadConfig, ScatterConfig, SliceConfig};
use tenferro_tensor::{Tensor, TypedTensor};

fn simple_gather_config() -> GatherConfig {
    GatherConfig {
        offset_dims: vec![],
        collapsed_slice_dims: vec![0],
        start_index_map: vec![0],
        index_vector_dim: 1,
        slice_sizes: vec![1],
    }
}

fn valid_gather_2d_config() -> GatherConfig {
    GatherConfig {
        offset_dims: vec![1],
        collapsed_slice_dims: vec![0],
        start_index_map: vec![0],
        index_vector_dim: 1,
        slice_sizes: vec![1, 2],
    }
}

fn diagonal_scatter_config() -> ScatterConfig {
    ScatterConfig {
        update_window_dims: vec![],
        inserted_window_dims: vec![0, 1],
        scatter_dims_to_operand_dims: vec![0, 1],
        index_vector_dim: 1,
    }
}

fn expect_invalid_config(result: crate::Result<Tensor>, op: &'static str) {
    assert!(matches!(
        result,
        Err(crate::Error::Validation { op: actual, .. }) if actual == op
    ));
}

fn expect_rank_mismatch(result: crate::Result<Tensor>, op: &'static str) {
    assert!(matches!(
        result,
        Err(crate::Error::Validation { op: actual, source: tenferro_tensor::ValidationError::RankMismatch { .. } }) if actual == op
    ));
}

fn expect_axis_oob(result: crate::Result<Tensor>, op: &'static str) {
    assert!(matches!(
        result,
        Err(crate::Error::Validation { op: actual, source: tenferro_tensor::ValidationError::AxisOutOfBounds { .. } }) if actual == op
    ));
}

fn expect_duplicate_axis(result: crate::Result<Tensor>, op: &'static str) {
    assert!(matches!(
        result,
        Err(crate::Error::Validation { op: actual, source: tenferro_tensor::ValidationError::DuplicateAxis { .. } }) if actual == op
    ));
}

#[test]
fn cpu_indexing_dispatch_covers_supported_dtypes() {
    let mut backend = crate::CpuEngine::serial();
    let indices = Tensor::from_vec_col_major(vec![2], vec![0_i64, 2]).unwrap();

    let f32_operand = Tensor::from_typed::<f32>(
        TypedTensor::from_vec_col_major(vec![3], vec![1.0, 2.0, 3.0]).unwrap(),
    );
    assert_eq!(
        gather(&f32_operand, &indices, &simple_gather_config())
            .unwrap()
            .shape(),
        &[2]
    );

    let c32_operand = Tensor::from_typed::<tenferro_tensor::Complex32>(
        TypedTensor::from_vec_col_major(
            vec![3],
            vec![
                Complex32::new(1.0, 0.0),
                Complex32::new(2.0, 1.0),
                Complex32::new(3.0, 2.0),
            ],
        )
        .unwrap(),
    );
    assert_eq!(
        gather(&c32_operand, &indices, &simple_gather_config())
            .unwrap()
            .shape(),
        &[2]
    );

    let c64_operand = Tensor::from_typed::<tenferro_tensor::Complex64>(
        TypedTensor::from_vec_col_major(
            vec![3],
            vec![
                Complex64::new(1.0, 0.0),
                Complex64::new(2.0, 1.0),
                Complex64::new(3.0, 2.0),
            ],
        )
        .unwrap(),
    );
    assert_eq!(
        gather(&c64_operand, &indices, &simple_gather_config())
            .unwrap()
            .shape(),
        &[2]
    );

    let i32_operand = Tensor::from_vec_col_major(vec![3], vec![1_i32, 2, 3]).unwrap();
    assert_eq!(
        gather(&i32_operand, &indices, &simple_gather_config())
            .unwrap()
            .shape(),
        &[2]
    );

    let i64_operand = Tensor::from_vec_col_major(vec![3], vec![1_i64, 2, 3]).unwrap();
    assert_eq!(
        gather(&i64_operand, &indices, &simple_gather_config())
            .unwrap()
            .shape(),
        &[2]
    );

    let bool_operand = Tensor::from_vec_col_major(vec![3], vec![true, false, true]).unwrap();
    assert_eq!(
        gather(&bool_operand, &indices, &simple_gather_config())
            .unwrap()
            .shape(),
        &[2]
    );

    let scatter_indices = Tensor::from_vec_col_major(vec![2, 2], vec![0_i64, 1, 0, 1]).unwrap();

    let f32_updates = Tensor::from_typed::<f32>(
        TypedTensor::from_vec_col_major(vec![2], vec![5.0, 6.0]).unwrap(),
    );
    assert_eq!(
        scatter(
            &Tensor::from_typed::<f32>(TypedTensor::zeros(vec![2, 2]).unwrap()),
            &scatter_indices,
            &f32_updates,
            &diagonal_scatter_config(),
        )
        .unwrap()
        .shape(),
        &[2, 2]
    );

    let c32_updates = Tensor::from_typed::<tenferro_tensor::Complex32>(
        TypedTensor::from_vec_col_major(
            vec![2],
            vec![Complex32::new(5.0, 1.0), Complex32::new(6.0, 2.0)],
        )
        .unwrap(),
    );
    assert_eq!(
        scatter(
            &Tensor::from_typed::<tenferro_tensor::Complex32>(
                TypedTensor::zeros(vec![2, 2]).unwrap()
            ),
            &scatter_indices,
            &c32_updates,
            &diagonal_scatter_config(),
        )
        .unwrap()
        .shape(),
        &[2, 2]
    );

    let c64_updates = Tensor::from_typed::<tenferro_tensor::Complex64>(
        TypedTensor::from_vec_col_major(
            vec![2],
            vec![Complex64::new(5.0, 1.0), Complex64::new(6.0, 2.0)],
        )
        .unwrap(),
    );
    assert_eq!(
        scatter(
            &Tensor::from_typed::<tenferro_tensor::Complex64>(
                TypedTensor::zeros(vec![2, 2]).unwrap()
            ),
            &scatter_indices,
            &c64_updates,
            &diagonal_scatter_config(),
        )
        .unwrap()
        .shape(),
        &[2, 2]
    );

    assert_eq!(
        scatter(
            &Tensor::from_vec_col_major(vec![2, 2], vec![0_i64; 4]).unwrap(),
            &scatter_indices,
            &Tensor::from_vec_col_major(vec![2], vec![1_i64, 2]).unwrap(),
            &diagonal_scatter_config(),
        )
        .unwrap()
        .shape(),
        &[2, 2]
    );
    assert!(matches!(
        scatter(
            &Tensor::from_vec_col_major(vec![2, 2], vec![false; 4]).unwrap(),
            &scatter_indices,
            &Tensor::from_vec_col_major(vec![2], vec![true, false]).unwrap(),
            &diagonal_scatter_config(),
        ),
        Err(crate::Error::Unsupported { op: "scatter", .. })
    ));
    assert!(matches!(
        scatter(
            &Tensor::from_typed::<f32>(TypedTensor::zeros(vec![2, 2]).unwrap()),
            &scatter_indices,
            &Tensor::from_typed::<f64>(TypedTensor::zeros(vec![2]).unwrap()),
            &diagonal_scatter_config(),
        ),
        Err(crate::Error::Validation {
            op: "scatter",
            source: tenferro_tensor::ValidationError::DTypeMismatch { .. },
        })
    ));

    let slice_cfg = SliceConfig {
        starts: vec![0],
        limits: vec![2],
        strides: vec![1],
    };
    assert_eq!(
        crate::test_support::on_engine(&mut backend, |__s| {
            __s.slice_read(TensorRead::from_tensor(&f32_operand), &slice_cfg)
        })
        .unwrap()
        .unwrap()
        .shape(),
        &[2]
    );
    assert_eq!(
        crate::test_support::on_engine(&mut backend, |__s| {
            __s.slice_read(TensorRead::from_tensor(&i64_operand), &slice_cfg)
        })
        .unwrap()
        .unwrap()
        .shape(),
        &[2]
    );
    assert_eq!(
        crate::test_support::on_engine(&mut backend, |__s| {
            __s.slice_read(TensorRead::from_tensor(&bool_operand), &slice_cfg)
        })
        .unwrap()
        .unwrap()
        .shape(),
        &[2]
    );
    assert_eq!(
        crate::test_support::on_engine(&mut backend, |__s| {
            __s.slice_read(TensorRead::from_tensor(&c32_operand), &slice_cfg)
        })
        .unwrap()
        .unwrap()
        .shape(),
        &[2]
    );
    assert_eq!(
        crate::test_support::on_engine(&mut backend, |__s| {
            __s.slice_read(TensorRead::from_tensor(&c64_operand), &slice_cfg)
        })
        .unwrap()
        .unwrap()
        .shape(),
        &[2]
    );

    let starts = Tensor::from_vec_col_major(vec![1], vec![1_i64]).unwrap();
    assert_eq!(
        dynamic_slice(&f32_operand, &starts, &[2]).unwrap().shape(),
        &[2]
    );
    assert_eq!(
        dynamic_slice(&c32_operand, &starts, &[2]).unwrap().shape(),
        &[2]
    );
    assert_eq!(
        dynamic_slice(&c64_operand, &starts, &[2]).unwrap().shape(),
        &[2]
    );
    assert_eq!(
        dynamic_slice(&i64_operand, &starts, &[2]).unwrap().shape(),
        &[2]
    );
    assert_eq!(
        dynamic_slice(&bool_operand, &starts, &[2]).unwrap().shape(),
        &[2]
    );

    let pad_cfg = PadConfig {
        edge_padding_low: vec![1],
        edge_padding_high: vec![1],
        interior_padding: vec![0],
    };
    assert_eq!(pad(&f32_operand, &pad_cfg).unwrap().shape(), &[5]);
    assert_eq!(pad(&i64_operand, &pad_cfg).unwrap().shape(), &[5]);
    assert_eq!(pad(&bool_operand, &pad_cfg).unwrap().shape(), &[5]);
    assert_eq!(pad(&c32_operand, &pad_cfg).unwrap().shape(), &[5]);
    assert_eq!(pad(&c64_operand, &pad_cfg).unwrap().shape(), &[5]);

    let mut backend = crate::CpuEngine::serial();
    assert_eq!(
        crate::test_support::on_engine(&mut backend, |__s| {
            __s.concatenate_read(
                &[
                    TensorRead::from_tensor(&f32_operand),
                    TensorRead::from_tensor(&f32_operand),
                ],
                0,
            )
        })
        .unwrap()
        .unwrap()
        .shape(),
        &[6]
    );
    assert_eq!(
        crate::test_support::on_engine(&mut backend, |__s| {
            __s.concatenate_read(
                &[
                    TensorRead::from_tensor(&i64_operand),
                    TensorRead::from_tensor(&i64_operand),
                ],
                0,
            )
        })
        .unwrap()
        .unwrap()
        .shape(),
        &[6]
    );
    assert_eq!(
        crate::test_support::on_engine(&mut backend, |__s| {
            __s.concatenate_read(
                &[
                    TensorRead::from_tensor(&c32_operand),
                    TensorRead::from_tensor(&c32_operand),
                ],
                0,
            )
        })
        .unwrap()
        .unwrap()
        .shape(),
        &[6]
    );
    assert_eq!(
        crate::test_support::on_engine(&mut backend, |__s| {
            __s.concatenate_read(
                &[
                    TensorRead::from_tensor(&c64_operand),
                    TensorRead::from_tensor(&c64_operand),
                ],
                0,
            )
        })
        .unwrap()
        .unwrap()
        .shape(),
        &[6]
    );

    assert_eq!(
        crate::test_support::on_engine(&mut backend, |__s| {
            __s.reverse_read(TensorRead::from_tensor(&f32_operand), &[0])
        })
        .unwrap()
        .unwrap()
        .shape(),
        &[3]
    );
    assert_eq!(
        crate::test_support::on_engine(&mut backend, |__s| {
            __s.reverse_read(TensorRead::from_tensor(&i64_operand), &[0])
        })
        .unwrap()
        .unwrap()
        .shape(),
        &[3]
    );
    assert_eq!(
        crate::test_support::on_engine(&mut backend, |__s| {
            __s.reverse_read(TensorRead::from_tensor(&bool_operand), &[0])
        })
        .unwrap()
        .unwrap()
        .shape(),
        &[3]
    );
    assert_eq!(
        crate::test_support::on_engine(&mut backend, |__s| {
            __s.reverse_read(TensorRead::from_tensor(&c32_operand), &[0])
        })
        .unwrap()
        .unwrap()
        .shape(),
        &[3]
    );
    assert_eq!(
        crate::test_support::on_engine(&mut backend, |__s| {
            __s.reverse_read(TensorRead::from_tensor(&c64_operand), &[0])
        })
        .unwrap()
        .unwrap()
        .shape(),
        &[3]
    );
}

#[test]
fn static_erased_indexing_preserves_bool_values_and_empty_shapes() {
    let mut backend = crate::test_support::cpu_engine(2).unwrap();
    let mut input = Tensor::from_vec_col_major(vec![4], vec![true, false, true, false]).unwrap();
    let sliced = crate::test_support::on_engine(&mut backend, |__s| {
        __s.slice_read(
            TensorRead::from_tensor(&input),
            &SliceConfig {
                starts: vec![1],
                limits: vec![4],
                strides: vec![2],
            },
        )
    })
    .unwrap()
    .unwrap();
    assert_eq!(sliced.as_slice::<bool>().unwrap(), &[false, false]);

    let reversed = crate::test_support::on_engine(&mut backend, |__s| {
        __s.reverse_read(TensorRead::from_tensor(&input), &[0])
    })
    .unwrap()
    .unwrap();
    assert_eq!(
        reversed.as_slice::<bool>().unwrap(),
        &[false, true, false, true]
    );
    let concatenated = crate::test_support::on_engine(&mut backend, |__s| {
        __s.concatenate_read(
            &[
                TensorRead::from_tensor(&sliced),
                TensorRead::from_tensor(&reversed),
            ],
            0,
        )
    })
    .unwrap()
    .unwrap();
    assert_eq!(
        concatenated.as_slice::<bool>().unwrap(),
        &[false, false, false, true, false, true]
    );
    let Some(input) = input.as_typed_mut::<bool>() else {
        panic!("test input must remain Bool");
    };
    input.host_data_mut().unwrap().fill(true);
    assert_eq!(
        sliced.as_slice::<bool>().unwrap(),
        &[false, false],
        "mutating the input after handoff must not change the copied output"
    );
    assert_eq!(
        reversed.as_slice::<bool>().unwrap(),
        &[false, true, false, true],
        "static replay outputs must own their destination storage"
    );

    let empty = Tensor::from_vec_col_major(vec![0], Vec::<bool>::new()).unwrap();
    let empty_slice = crate::test_support::on_engine(&mut backend, |__s| {
        __s.slice_read(
            TensorRead::from_tensor(&empty),
            &SliceConfig {
                starts: vec![0],
                limits: vec![0],
                strides: vec![1],
            },
        )
    })
    .unwrap()
    .unwrap();
    assert!(empty_slice.as_slice::<bool>().unwrap().is_empty());
    assert!(crate::test_support::on_engine(&mut backend, |__s| {
        __s.reverse_read(TensorRead::from_tensor(&empty), &[0])
    })
    .unwrap()
    .unwrap()
    .as_slice::<bool>()
    .unwrap()
    .is_empty());
    assert!(crate::test_support::on_engine(&mut backend, |__s| {
        __s.concatenate_read(
            &[
                TensorRead::from_tensor(&empty),
                TensorRead::from_tensor(&empty),
            ],
            0,
        )
    })
    .unwrap()
    .unwrap()
    .as_slice::<bool>()
    .unwrap()
    .is_empty());

    let padded = crate::test_support::on_engine(&mut backend, |__s| {
        __s.pad_read(
            TensorRead::from_tensor(&empty),
            &PadConfig {
                edge_padding_low: vec![1],
                edge_padding_high: vec![2],
                interior_padding: vec![0],
            },
        )
    })
    .unwrap()
    .unwrap();
    assert_eq!(padded.as_slice::<bool>().unwrap(), &[false; 3]);
}

#[test]
fn cpu_slice_limit_over_dimension_is_invalid_configuration() {
    let mut backend = crate::CpuEngine::serial();
    let input = Tensor::from_typed::<f64>(
        TypedTensor::from_vec_col_major(vec![2], vec![1.0, 2.0]).unwrap(),
    );
    let error = crate::test_support::on_engine(&mut backend, |__s| {
        __s.slice_read(
            TensorRead::from_tensor(&input),
            &SliceConfig {
                starts: vec![0],
                limits: vec![3],
                strides: vec![1],
            },
        )
    })
    .unwrap()
    .unwrap_err();

    assert!(matches!(
        error,
        crate::Error::Validation {
            op: "slice",
            source: tenferro_tensor::ValidationError::InvalidArgument {
                argument: "configuration",
                message,
            },
        } if message == "limit 3 on axis 0 exceeds dimension size 2"
    ));
}

#[test]
fn cpu_indexing_validation_covers_error_branches() {
    let mut backend = crate::CpuEngine::serial();
    let input = Tensor::from_typed::<f64>(
        TypedTensor::from_vec_col_major(vec![2], vec![1.0, 2.0]).unwrap(),
    );

    expect_rank_mismatch(
        crate::test_support::on_engine(&mut backend, |__s| {
            __s.slice_read(
                TensorRead::from_tensor(&input),
                &SliceConfig {
                    starts: vec![0],
                    limits: vec![2, 2],
                    strides: vec![1],
                },
            )
        })
        .unwrap(),
        "slice",
    );
    expect_rank_mismatch(
        crate::test_support::on_engine(&mut backend, |__s| {
            __s.slice_read(
                TensorRead::from_tensor(&input),
                &SliceConfig {
                    starts: vec![0],
                    limits: vec![2],
                    strides: vec![1, 1],
                },
            )
        })
        .unwrap(),
        "slice",
    );
    expect_invalid_config(
        crate::test_support::on_engine(&mut backend, |__s| {
            __s.slice_read(
                TensorRead::from_tensor(&input),
                &SliceConfig {
                    starts: vec![2],
                    limits: vec![1],
                    strides: vec![1],
                },
            )
        })
        .unwrap(),
        "slice",
    );
    expect_invalid_config(
        crate::test_support::on_engine(&mut backend, |__s| {
            __s.slice_read(
                TensorRead::from_tensor(&input),
                &SliceConfig {
                    starts: vec![0],
                    limits: vec![3],
                    strides: vec![1],
                },
            )
        })
        .unwrap(),
        "slice",
    );
    expect_invalid_config(
        crate::test_support::on_engine(&mut backend, |__s| {
            __s.slice_read(
                TensorRead::from_tensor(&input),
                &SliceConfig {
                    starts: vec![0],
                    limits: vec![2],
                    strides: vec![0],
                },
            )
        })
        .unwrap(),
        "slice",
    );

    let matrix = Tensor::from_typed::<f64>(
        TypedTensor::from_vec_col_major(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]).unwrap(),
    );
    let starts_len2 = Tensor::from_vec_col_major(vec![2], vec![0_i64, 0]).unwrap();
    expect_rank_mismatch(
        crate::test_support::on_engine(&mut backend, |__s| {
            __s.dynamic_slice_read(
                TensorRead::from_tensor(&matrix),
                TensorRead::from_tensor(&starts_len2),
                &[1],
            )
        })
        .unwrap(),
        "dynamic_slice",
    );
    let starts_2d = Tensor::from_vec_col_major(vec![1, 1], vec![0_i64]).unwrap();
    expect_invalid_config(
        crate::test_support::on_engine(&mut backend, |__s| {
            __s.dynamic_slice_read(
                TensorRead::from_tensor(&matrix),
                TensorRead::from_tensor(&starts_2d),
                &[1, 1],
            )
        })
        .unwrap(),
        "dynamic_slice",
    );
    let starts_len1 = Tensor::from_vec_col_major(vec![1], vec![0_i64]).unwrap();
    expect_invalid_config(
        crate::test_support::on_engine(&mut backend, |__s| {
            __s.dynamic_slice_read(
                TensorRead::from_tensor(&matrix),
                TensorRead::from_tensor(&starts_len1),
                &[1, 1],
            )
        })
        .unwrap(),
        "dynamic_slice",
    );

    expect_rank_mismatch(
        crate::test_support::on_engine(&mut backend, |__s| {
            __s.pad_read(
                TensorRead::from_tensor(&input),
                &PadConfig {
                    edge_padding_low: vec![0, 0],
                    edge_padding_high: vec![0],
                    interior_padding: vec![0],
                },
            )
        })
        .unwrap(),
        "pad",
    );
    expect_rank_mismatch(
        crate::test_support::on_engine(&mut backend, |__s| {
            __s.pad_read(
                TensorRead::from_tensor(&input),
                &PadConfig {
                    edge_padding_low: vec![0],
                    edge_padding_high: vec![0],
                    interior_padding: vec![0, 0],
                },
            )
        })
        .unwrap(),
        "pad",
    );
    expect_invalid_config(
        crate::test_support::on_engine(&mut backend, |__s| {
            __s.pad_read(
                TensorRead::from_tensor(&input),
                &PadConfig {
                    edge_padding_low: vec![0],
                    edge_padding_high: vec![0],
                    interior_padding: vec![-1],
                },
            )
        })
        .unwrap(),
        "pad",
    );
    expect_invalid_config(
        crate::test_support::on_engine(&mut backend, |__s| {
            __s.pad_read(
                TensorRead::from_tensor(&input),
                &PadConfig {
                    edge_padding_low: vec![0],
                    edge_padding_high: vec![0],
                    interior_padding: vec![i64::MAX],
                },
            )
        })
        .unwrap(),
        "pad",
    );
    expect_invalid_config(
        crate::test_support::on_engine(&mut backend, |__s| {
            __s.pad_read(
                TensorRead::from_tensor(&input),
                &PadConfig {
                    edge_padding_low: vec![i64::MAX],
                    edge_padding_high: vec![1],
                    interior_padding: vec![0],
                },
            )
        })
        .unwrap(),
        "pad",
    );
    expect_invalid_config(
        crate::test_support::on_engine(&mut backend, |__s| {
            __s.pad_read(
                TensorRead::from_tensor(&input),
                &PadConfig {
                    edge_padding_low: vec![-3],
                    edge_padding_high: vec![0],
                    interior_padding: vec![0],
                },
            )
        })
        .unwrap(),
        "pad",
    );

    let operand_2d = Tensor::from_typed::<f64>(
        TypedTensor::from_vec_col_major(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]).unwrap(),
    );
    let idx = Tensor::from_vec_col_major(vec![1, 1], vec![0_i64]).unwrap();
    let idx2 = Tensor::from_vec_col_major(vec![1, 2], vec![0_i64, 0]).unwrap();

    expect_invalid_config(
        gather(
            &operand_2d,
            &Tensor::from_typed::<f32>(
                TypedTensor::from_vec_col_major(vec![1, 1], vec![0.5]).unwrap(),
            ),
            &valid_gather_2d_config(),
        ),
        "index_tensor",
    );
    expect_invalid_config(
        gather(
            &operand_2d,
            &Tensor::from_typed::<f32>(
                TypedTensor::from_vec_col_major(vec![1, 1], vec![16_777_218.0]).unwrap(),
            ),
            &valid_gather_2d_config(),
        ),
        "index_tensor",
    );
    expect_invalid_config(
        gather(
            &operand_2d,
            &Tensor::from_typed::<f64>(
                TypedTensor::from_vec_col_major(vec![1, 1], vec![9_007_199_254_740_994.0]).unwrap(),
            ),
            &valid_gather_2d_config(),
        ),
        "index_tensor",
    );

    let mut gather_cfg = valid_gather_2d_config();
    gather_cfg.slice_sizes = vec![1];
    expect_rank_mismatch(gather(&operand_2d, &idx, &gather_cfg), "gather");

    let mut gather_cfg = valid_gather_2d_config();
    gather_cfg.collapsed_slice_dims = vec![2];
    expect_axis_oob(gather(&operand_2d, &idx, &gather_cfg), "gather");

    let mut gather_cfg = valid_gather_2d_config();
    gather_cfg.collapsed_slice_dims = vec![0, 0];
    expect_duplicate_axis(gather(&operand_2d, &idx, &gather_cfg), "gather");

    let mut gather_cfg = valid_gather_2d_config();
    gather_cfg.slice_sizes = vec![2, 1];
    expect_invalid_config(gather(&operand_2d, &idx, &gather_cfg), "gather");

    let mut gather_cfg = valid_gather_2d_config();
    gather_cfg.start_index_map = vec![0, 1];
    expect_invalid_config(gather(&operand_2d, &idx, &gather_cfg), "gather");

    let mut gather_cfg = valid_gather_2d_config();
    gather_cfg.start_index_map = vec![2];
    expect_axis_oob(gather(&operand_2d, &idx, &gather_cfg), "gather");

    let mut gather_cfg = valid_gather_2d_config();
    gather_cfg.start_index_map = vec![0, 0];
    expect_duplicate_axis(gather(&operand_2d, &idx2, &gather_cfg), "gather");

    let mut gather_cfg = valid_gather_2d_config();
    gather_cfg.offset_dims = vec![];
    expect_invalid_config(gather(&operand_2d, &idx, &gather_cfg), "gather");

    let mut gather_cfg = valid_gather_2d_config();
    gather_cfg.offset_dims = vec![2];
    expect_axis_oob(gather(&operand_2d, &idx, &gather_cfg), "gather");

    let gather_cfg = GatherConfig {
        offset_dims: vec![0, 0],
        collapsed_slice_dims: vec![],
        start_index_map: vec![0],
        index_vector_dim: 1,
        slice_sizes: vec![1, 1],
    };
    expect_duplicate_axis(gather(&operand_2d, &idx, &gather_cfg), "gather");

    let updates =
        Tensor::from_typed::<f64>(TypedTensor::from_vec_col_major(vec![1], vec![5.0]).unwrap());
    let mut scatter_cfg = diagonal_scatter_config();
    scatter_cfg.inserted_window_dims = vec![2];
    expect_axis_oob(
        scatter(&operand_2d, &idx2, &updates, &scatter_cfg),
        "scatter",
    );

    let mut scatter_cfg = diagonal_scatter_config();
    scatter_cfg.inserted_window_dims = vec![0, 0];
    expect_duplicate_axis(
        scatter(&operand_2d, &idx2, &updates, &scatter_cfg),
        "scatter",
    );

    let mut scatter_cfg = diagonal_scatter_config();
    scatter_cfg.scatter_dims_to_operand_dims = vec![0];
    expect_invalid_config(
        scatter(&operand_2d, &idx2, &updates, &scatter_cfg),
        "scatter",
    );

    let mut scatter_cfg = diagonal_scatter_config();
    scatter_cfg.scatter_dims_to_operand_dims = vec![0, 2];
    expect_axis_oob(
        scatter(&operand_2d, &idx2, &updates, &scatter_cfg),
        "scatter",
    );

    let mut scatter_cfg = diagonal_scatter_config();
    scatter_cfg.scatter_dims_to_operand_dims = vec![0, 0];
    expect_duplicate_axis(
        scatter(&operand_2d, &idx2, &updates, &scatter_cfg),
        "scatter",
    );

    let scatter_cfg = ScatterConfig {
        update_window_dims: vec![],
        inserted_window_dims: vec![0],
        scatter_dims_to_operand_dims: vec![0, 1],
        index_vector_dim: 1,
    };
    expect_invalid_config(
        scatter(&operand_2d, &idx2, &updates, &scatter_cfg),
        "scatter",
    );

    let scatter_cfg = ScatterConfig {
        update_window_dims: vec![0, 1],
        inserted_window_dims: vec![],
        scatter_dims_to_operand_dims: vec![0, 1],
        index_vector_dim: 1,
    };
    expect_invalid_config(
        scatter(&operand_2d, &idx2, &updates, &scatter_cfg),
        "scatter",
    );

    let scatter_cfg = diagonal_scatter_config();
    let bad_batch_updates =
        Tensor::from_typed::<f64>(TypedTensor::from_vec_col_major(vec![1, 1], vec![5.0]).unwrap());
    expect_invalid_config(
        scatter(&operand_2d, &idx2, &bad_batch_updates, &scatter_cfg),
        "scatter",
    );

    let scatter_cfg = ScatterConfig {
        update_window_dims: vec![2],
        inserted_window_dims: vec![0],
        scatter_dims_to_operand_dims: vec![0, 1],
        index_vector_dim: 1,
    };
    let updates_2d =
        Tensor::from_typed::<f64>(TypedTensor::from_vec_col_major(vec![1, 1], vec![5.0]).unwrap());
    expect_axis_oob(
        scatter(&operand_2d, &idx2, &updates_2d, &scatter_cfg),
        "scatter",
    );

    let scatter_cfg = ScatterConfig {
        update_window_dims: vec![0, 0],
        inserted_window_dims: vec![],
        scatter_dims_to_operand_dims: vec![0, 1],
        index_vector_dim: 1,
    };
    let updates_3d = Tensor::from_typed::<f64>(
        TypedTensor::from_vec_col_major(vec![1, 1, 1], vec![5.0]).unwrap(),
    );
    expect_duplicate_axis(
        scatter(&operand_2d, &idx2, &updates_3d, &scatter_cfg),
        "scatter",
    );

    let scatter_cfg = diagonal_scatter_config();
    let mismatched_updates = Tensor::from_typed::<f64>(
        TypedTensor::from_vec_col_major(vec![3], vec![1.0, 2.0, 3.0]).unwrap(),
    );
    expect_invalid_config(
        scatter(&operand_2d, &idx2, &mismatched_updates, &scatter_cfg),
        "scatter",
    );
}

#[test]
fn cpu_pad_supports_signed_edge_cropping() {
    let input = Tensor::from_typed::<f64>(
        TypedTensor::from_vec_col_major(vec![5], vec![1.0, 2.0, 3.0, 4.0, 5.0]).unwrap(),
    );

    for (low, high, expected) in [
        (-2, 0, vec![3.0, 4.0, 5.0]),
        (0, -2, vec![1.0, 2.0, 3.0]),
        (-1, -1, vec![2.0, 3.0, 4.0]),
    ] {
        let output = pad(
            &input,
            &PadConfig {
                edge_padding_low: vec![low],
                edge_padding_high: vec![high],
                interior_padding: vec![0],
            },
        )
        .unwrap();
        assert_eq!(output.as_slice::<f64>().unwrap(), expected);
    }
}

#[test]
fn cpu_pad_skips_extreme_signed_positions_without_overflow() {
    let input = Tensor::from_typed::<f64>(
        TypedTensor::from_vec_col_major(vec![2], vec![1.0, 2.0]).unwrap(),
    );
    let output = pad(
        &input,
        &PadConfig {
            edge_padding_low: vec![i64::MAX],
            edge_padding_high: vec![i64::MIN],
            interior_padding: vec![0],
        },
    )
    .unwrap();

    assert_eq!(output.shape(), &[1]);
    assert_eq!(output.as_slice::<f64>().unwrap(), &[0.0]);
}

#[test]
fn cpu_pad_does_not_reject_signed_edges_before_checked_shape_validation() {
    let indexing_source = include_str!("../indexing.rs");
    assert!(!indexing_source.contains("config.edge_padding_low[axis] < 0"));
    assert!(!indexing_source.contains("config.edge_padding_high[axis] < 0"));
}

#[test]
fn cpu_exec_session_covers_dot_errors_and_reclaim_dispatch() {
    let mut backend = crate::CpuEngine::serial();
    crate::test_support::on_engine(&mut backend, |exec| {
        let f32_vec = Tensor::from_typed::<f32>(
            TypedTensor::from_vec_col_major(vec![2], vec![1.0, 2.0]).unwrap(),
        );
        let f64_vec = Tensor::from_typed::<f64>(
            TypedTensor::from_vec_col_major(vec![2], vec![1.0, 2.0]).unwrap(),
        );
        let dot_cfg = DotGeneralConfig {
            lhs_contracting_dims: [0].as_slice().into(),
            rhs_contracting_dims: [0].as_slice().into(),
            lhs_batch_dims: [].as_slice().into(),
            rhs_batch_dims: [].as_slice().into(),
        };
        assert!(matches!(
            exec.dot_general_read(
                TensorRead::from_tensor(&f64_vec),
                TensorRead::from_tensor(&f32_vec),
                &dot_cfg
            ),
            Err(crate::Error::Validation {
                op: "dot_general",
                source: tenferro_tensor::ValidationError::DTypeMismatch { .. },
            })
        ));

        exec.reclaim_buffer(Tensor::from_typed::<f32>(
            TypedTensor::zeros(vec![1]).unwrap(),
        ));
        exec.reclaim_buffer(Tensor::from_typed::<f64>(
            TypedTensor::zeros(vec![1]).unwrap(),
        ));
        exec.reclaim_buffer(Tensor::from_typed::<tenferro_tensor::Complex32>(
            TypedTensor::zeros(vec![1]).unwrap(),
        ));
        exec.reclaim_buffer(Tensor::from_typed::<tenferro_tensor::Complex64>(
            TypedTensor::zeros(vec![1]).unwrap(),
        ));
    })
    .unwrap();
}
