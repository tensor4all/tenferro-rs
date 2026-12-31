mod common;

use common::{destination, logical};
use num_complex::{Complex32, Complex64};
use std::slice::from_mut;
use tenferro_core::{
    layout::Layout,
    op::{apply, run_into, Error, Input},
    tensor::{DType, Tensor},
};
use tenferro_cpu::one_route::serial;
use tenferro_route_ops::{
    DynamicSlice, DynamicUpdateSlice, Gather, IndexSelect, Scatter, TakeAlongAxis, TakeAxis,
    TakeBlock, TakeCols, TakeRows,
};

fn engine() -> tenferro_core::engine::Engine {
    serial()
}

fn simple_gather() -> Gather {
    Gather {
        offset_dims: vec![],
        collapsed_slice_dims: vec![0],
        start_index_map: vec![0],
        index_vector_dim: 1,
        slice_sizes: vec![1],
    }
}

fn diagonal_scatter() -> Scatter {
    Scatter {
        update_window_dims: vec![],
        inserted_window_dims: vec![0, 1],
        scatter_dims_to_operand_dims: vec![0, 1],
        index_vector_dim: 1,
    }
}

#[test]
fn gather_supports_index_dtypes_implicit_vector_and_clamping() {
    let mut e = engine();
    let operand = Tensor::new([5], &[10.0_f64, 20.0, 30.0, 40.0, 50.0])
        .unwrap()
        .into_dyn();
    for indices in [
        Tensor::new([3, 1], &[0_i64, 2, 4]).unwrap().into_dyn(),
        Tensor::new([3, 1], &[0_i32, 2, 4]).unwrap().into_dyn(),
        Tensor::new([3, 1], &[0.0_f32, 2.0, 4.0])
            .unwrap()
            .into_dyn(),
        Tensor::new([3, 1], &[0.0_f64, 2.0, 4.0])
            .unwrap()
            .into_dyn(),
    ] {
        let out = apply(&simple_gather(), &mut e, [&operand, &indices]).unwrap();
        assert_eq!(logical::<f64>(&out), [10.0, 30.0, 50.0]);
    }

    let implicit = Tensor::new([3], &[4_i64, 1, 0]).unwrap().into_dyn();
    let out = apply(&simple_gather(), &mut e, [&operand, &implicit]).unwrap();
    assert_eq!(logical::<f64>(&out), [50.0, 20.0, 10.0]);

    let clamped = Tensor::new([3, 1], &[-2_i64, 9, 1]).unwrap().into_dyn();
    let out = apply(&simple_gather(), &mut e, [&operand, &clamped]).unwrap();
    assert_eq!(logical::<f64>(&out), [10.0, 50.0, 20.0]);

    let strided_operand = Tensor::new([2, 3], &[1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0])
        .unwrap()
        .into_dyn()
        .t();
    let idx = Tensor::new([2, 1], &[0_i64, 2]).unwrap().into_dyn();
    let config = Gather {
        offset_dims: vec![1],
        collapsed_slice_dims: vec![1],
        start_index_map: vec![1],
        index_vector_dim: 1,
        slice_sizes: vec![2, 1],
    };
    let out = apply(&config, &mut e, [&strided_operand, &idx]).unwrap();
    assert_eq!(out.layout().dims(), &[2, 2]);
    assert_eq!(logical::<f64>(&out), [1.0, 2.0, 3.0, 4.0]);

    let bools = Tensor::new([2], &[true, false]).unwrap().into_dyn();
    let idx = Tensor::new([2, 1], &[1_i64, 1]).unwrap().into_dyn();
    let config = Gather {
        offset_dims: vec![],
        collapsed_slice_dims: vec![0],
        start_index_map: vec![0],
        index_vector_dim: 1,
        slice_sizes: vec![1],
    };
    assert_eq!(
        logical::<bool>(&apply(&config, &mut e, [&bools, &idx]).unwrap()),
        [false, false]
    );

    for bad in [
        Tensor::new([1, 1], &[1.5_f64]).unwrap().into_dyn(),
        Tensor::new([1, 1], &[9_007_199_254_740_995.0_f64])
            .unwrap()
            .into_dyn(),
        Tensor::new([1, 1], &[Complex64::new(1.0, 0.0)])
            .unwrap()
            .into_dyn(),
        Tensor::new([1, 1], &[true]).unwrap().into_dyn(),
    ] {
        assert!(apply(&simple_gather(), &mut e, [&operand, &bad]).is_err());
    }

    let idx = Tensor::new([1, 1], &[0_i64]).unwrap().into_dyn();
    let bad_config = Gather {
        offset_dims: vec![2],
        collapsed_slice_dims: vec![0],
        start_index_map: vec![0],
        index_vector_dim: 1,
        slice_sizes: vec![1],
    };
    assert!(apply(&bad_config, &mut e, [&operand, &idx]).is_err());
    let bad_config = Gather {
        offset_dims: vec![],
        collapsed_slice_dims: vec![0],
        start_index_map: vec![0],
        index_vector_dim: 1,
        slice_sizes: vec![2],
    };
    assert!(apply(&bad_config, &mut e, [&operand, &idx]).is_err());
    let bools = Tensor::new([2], &[true, false]).unwrap().into_dyn();
    let bool_idx = Tensor::new([2, 1], &[1_i64, 1]).unwrap().into_dyn();
    assert_eq!(
        logical::<bool>(&apply(&simple_gather(), &mut e, [&bools, &bool_idx]).unwrap()),
        [false, false]
    );
}

#[test]
fn scatter_is_additive_clamps_and_rejects_bool() {
    let mut e = engine();
    let operand = Tensor::new([3, 3], &[0.0_f64; 9]).unwrap().into_dyn();
    for indices in [
        Tensor::new([3, 2], &[0_i64, 1, 2, 0, 1, 2])
            .unwrap()
            .into_dyn(),
        Tensor::new([3, 2], &[0_i32, 1, 2, 0, 1, 2])
            .unwrap()
            .into_dyn(),
    ] {
        let updates = Tensor::new([3], &[5.0_f64, 6.0, 7.0]).unwrap().into_dyn();
        let out = apply(&diagonal_scatter(), &mut e, [&operand, &indices, &updates]).unwrap();
        assert_eq!(
            logical::<f64>(&out),
            [5.0, 0.0, 0.0, 0.0, 6.0, 0.0, 0.0, 0.0, 7.0]
        );
    }

    let base = Tensor::new([4], &[0.0_f64; 4]).unwrap().into_dyn();
    let indices = Tensor::new([3, 1], &[-1_i64, 2, 4]).unwrap().into_dyn();
    let updates = Tensor::new([3], &[5.0_f64, 6.0, 7.0]).unwrap().into_dyn();
    let config = Scatter {
        update_window_dims: vec![],
        inserted_window_dims: vec![0],
        scatter_dims_to_operand_dims: vec![0],
        index_vector_dim: 1,
    };
    let out = apply(&config, &mut e, [&base, &indices, &updates]).unwrap();
    assert_eq!(logical::<f64>(&out), [5.0, 0.0, 6.0, 7.0]);

    // Overlapping updates accumulate in replay order.
    let indices = Tensor::new([2, 1], &[1_i64, 1]).unwrap().into_dyn();
    let updates = Tensor::new([2], &[5.0_f64, 6.0]).unwrap().into_dyn();
    let out = apply(&config, &mut e, [&base, &indices, &updates]).unwrap();
    assert_eq!(logical::<f64>(&out), [0.0, 11.0, 0.0, 0.0]);

    let bools = Tensor::new([3, 3], &[false; 9]).unwrap().into_dyn();
    let idx = Tensor::new([3, 2], &[0_i64, 1, 2, 0, 1, 2])
        .unwrap()
        .into_dyn();
    let upd = Tensor::new([3], &[true; 3]).unwrap().into_dyn();
    assert!(apply(&diagonal_scatter(), &mut e, [&bools, &idx, &upd]).is_err());

    let bad = Scatter {
        update_window_dims: vec![0, 3],
        inserted_window_dims: vec![0],
        scatter_dims_to_operand_dims: vec![1, 2],
        index_vector_dim: 1,
    };
    let operand = Tensor::new([3, 3, 3], &[0.0_f64; 27]).unwrap().into_dyn();
    let idx = Tensor::new([3, 2], &[0_i64, 0, 1, 1, 2, 2])
        .unwrap()
        .into_dyn();
    let upd = Tensor::new([3, 3, 3], &[0.0_f64; 27]).unwrap().into_dyn();
    assert!(apply(&bad, &mut e, [&operand, &idx, &upd]).is_err());
}

#[test]
fn dynamic_slice_and_update_clamp_starts_and_accept_index_dtypes() {
    let mut e = engine();
    let input = Tensor::new(
        [4, 4],
        &(1..=16).map(|value| value as f64).collect::<Vec<_>>(),
    )
    .unwrap()
    .into_dyn();
    for starts in [
        Tensor::new([2], &[2_i64, 3]).unwrap().into_dyn(),
        Tensor::new([2], &[2_i32, 3]).unwrap().into_dyn(),
        Tensor::new([2], &[2.0_f32, 3.0]).unwrap().into_dyn(),
        Tensor::new([2], &[2.0_f64, 3.0]).unwrap().into_dyn(),
    ] {
        let out = apply(
            &DynamicSlice {
                slice_sizes: vec![2, 2],
            },
            &mut e,
            [&input, &starts],
        )
        .unwrap();
        assert_eq!(logical::<f64>(&out), [11.0, 12.0, 15.0, 16.0]);
    }
    assert!(apply(
        &DynamicSlice {
            slice_sizes: vec![3],
        },
        &mut e,
        [
            &Tensor::new([2], &[1.0_f64, 2.0]).unwrap().into_dyn(),
            &Tensor::new([1], &[0_i64]).unwrap().into_dyn()
        ]
    )
    .is_err());
    let starts = Tensor::new([1, 1], &[0_i64]).unwrap().into_dyn();
    assert!(apply(
        &DynamicSlice {
            slice_sizes: vec![1, 1],
        },
        &mut e,
        [&input, &starts]
    )
    .is_err());
    let bad_index = Tensor::new([2], &[true, false]).unwrap().into_dyn();
    assert!(apply(
        &DynamicSlice {
            slice_sizes: vec![1, 1],
        },
        &mut e,
        [&input, &bad_index]
    )
    .is_err());

    let operand = Tensor::new([5], &[10.0_f64, 11.0, 12.0, 13.0, 14.0])
        .unwrap()
        .into_dyn();
    let update = Tensor::new([3], &[1.0_f64, 2.0, 3.0]).unwrap().into_dyn();
    let starts = Tensor::new([1], &[4_i64]).unwrap().into_dyn();
    let out = apply(&DynamicUpdateSlice, &mut e, [&operand, &update, &starts]).unwrap();
    assert_eq!(logical::<f64>(&out), [10.0, 11.0, 1.0, 2.0, 3.0]);
    let starts = Tensor::new([1], &[0_i32]).unwrap().into_dyn();
    let out = apply(&DynamicUpdateSlice, &mut e, [&operand, &update, &starts]).unwrap();
    assert_eq!(logical::<f64>(&out), [1.0, 2.0, 3.0, 13.0, 14.0]);
    let bad = Tensor::new([2], &[0_i64, 0]).unwrap().into_dyn();
    assert!(apply(&DynamicUpdateSlice, &mut e, [&operand, &update, &bad]).is_err());
}

#[test]
fn axis_selection_helpers_match_the_old_api() {
    let mut e = engine();
    let input = Tensor::new([2, 3], &[1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0])
        .unwrap()
        .into_dyn();
    let selected = apply(
        &IndexSelect {
            axis: -1,
            positions: vec![2, 0, 2],
        },
        &mut e,
        [&input],
    )
    .unwrap();
    assert_eq!(selected.layout().dims(), &[2, 3]);
    assert_eq!(logical::<f64>(&selected), [5.0, 6.0, 1.0, 2.0, 5.0, 6.0]);
    assert!(apply(
        &IndexSelect {
            axis: 2,
            positions: vec![0],
        },
        &mut e,
        [&input]
    )
    .is_err());
    assert!(apply(
        &IndexSelect {
            axis: 0,
            positions: vec![2],
        },
        &mut e,
        [&input]
    )
    .is_err());

    let matrix = Tensor::new([3, 4], &(1..=12).map(|v| v as f64).collect::<Vec<_>>())
        .unwrap()
        .into_dyn();
    let rows = apply(&TakeRows { rows: vec![2, 0] }, &mut e, [&matrix]).unwrap();
    assert_eq!(rows.layout().dims(), &[2, 4]);
    assert_eq!(
        logical::<f64>(&rows),
        [3.0, 1.0, 6.0, 4.0, 9.0, 7.0, 12.0, 10.0]
    );
    let cols = apply(&TakeCols { cols: vec![3, 1] }, &mut e, [&matrix]).unwrap();
    assert_eq!(cols.layout().dims(), &[3, 2]);
    assert_eq!(logical::<f64>(&cols), [10.0, 11.0, 12.0, 4.0, 5.0, 6.0]);
    let block = apply(
        &TakeBlock {
            rows: vec![2, 0],
            cols: vec![3, 1],
        },
        &mut e,
        [&matrix],
    )
    .unwrap();
    assert_eq!(block.layout().dims(), &[2, 2]);
    assert_eq!(logical::<f64>(&block), [12.0, 10.0, 6.0, 4.0]);
    let alias = apply(
        &TakeAxis {
            axis: 0,
            indices: vec![1],
        },
        &mut e,
        [&matrix],
    )
    .unwrap();
    assert_eq!(logical::<f64>(&alias), [2.0, 5.0, 8.0, 11.0]);

    let empty = apply(
        &IndexSelect {
            axis: 0,
            positions: vec![],
        },
        &mut e,
        [&matrix],
    )
    .unwrap();
    assert_eq!(empty.layout().dims(), &[0, 4]);
    assert!(logical::<f64>(&empty).is_empty());
}

#[test]
fn take_along_axis_matches_numpy_and_validates() {
    let mut e = engine();
    let x = Tensor::new([2, 3], &[10.0_f64, 20.0, 30.0, 40.0, 50.0, 60.0])
        .unwrap()
        .into_dyn();
    let idx = Tensor::new([2, 1], &[2_i64, 0]).unwrap().into_dyn();
    let out = apply(&TakeAlongAxis { axis: 1 }, &mut e, [&x, &idx]).unwrap();
    assert_eq!(out.layout().dims(), &[2, 1]);
    assert_eq!(logical::<f64>(&out), [50.0, 20.0]);

    let idx = Tensor::new([1, 3], &[1_i64, 0, 1]).unwrap().into_dyn();
    let out = apply(&TakeAlongAxis { axis: 0 }, &mut e, [&x, &idx]).unwrap();
    assert_eq!(out.layout().dims(), &[1, 3]);
    assert_eq!(logical::<f64>(&out), [20.0, 30.0, 60.0]);

    // Broadcasting a unit index axis takes the whole extent.
    let idx = Tensor::new([2, 1], &[1_i32, 1]).unwrap().into_dyn();
    let out = apply(&TakeAlongAxis { axis: 1 }, &mut e, [&x, &idx]).unwrap();
    assert_eq!(logical::<f64>(&out), [30.0, 40.0]);

    let strided = x.t();
    let idx = Tensor::new([1, 2], &[2_i64, 0]).unwrap().into_dyn();
    let out = apply(&TakeAlongAxis { axis: 0 }, &mut e, [&strided, &idx]).unwrap();
    assert_eq!(out.layout().dims(), &[1, 2]);
    assert_eq!(logical::<f64>(&out), [50.0, 20.0]);

    assert!(apply(
        &TakeAlongAxis { axis: 1 },
        &mut e,
        [&x, &Tensor::new([2], &[0_i64, 1]).unwrap().into_dyn()]
    )
    .is_err());
    assert!(apply(
        &TakeAlongAxis { axis: 1 },
        &mut e,
        [
            &x,
            &Tensor::new([2, 1], &[0.0_f64, 1.0]).unwrap().into_dyn()
        ]
    )
    .is_err());
    assert!(apply(
        &TakeAlongAxis { axis: 2 },
        &mut e,
        [&x, &Tensor::new([2, 1], &[0_i64, 1]).unwrap().into_dyn()]
    )
    .is_err());
    let empty = Tensor::new([0, 2], &[] as &[f64]).unwrap().into_dyn();
    assert!(apply(
        &TakeAlongAxis { axis: 0 },
        &mut e,
        [
            &empty,
            &Tensor::new([1, 2], &[0_i64, 0]).unwrap().into_dyn()
        ]
    )
    .is_err());
}

#[test]
fn indexing_ops_cover_all_value_dtypes_and_conjugation() {
    let mut e = engine();
    let dtypes = [
        DType::F32,
        DType::F64,
        DType::I32,
        DType::I64,
        DType::Bool,
        DType::C32,
        DType::C64,
    ];
    let idx = Tensor::new([2, 1], &[1_i64, 0]).unwrap().into_dyn();
    for dtype in dtypes {
        let input = match dtype {
            DType::F32 => Tensor::new([2], &[1.0_f32, 2.0]).unwrap().into_dyn(),
            DType::F64 => Tensor::new([2], &[1.0_f64, 2.0]).unwrap().into_dyn(),
            DType::I32 => Tensor::new([2], &[1_i32, 2]).unwrap().into_dyn(),
            DType::I64 => Tensor::new([2], &[1_i64, 2]).unwrap().into_dyn(),
            DType::Bool => Tensor::new([2], &[true, false]).unwrap().into_dyn(),
            DType::C32 => Tensor::new([2], &[Complex32::new(1.0, 2.0), Complex32::new(3.0, -1.0)])
                .unwrap()
                .into_dyn(),
            DType::C64 => Tensor::new([2], &[Complex64::new(1.0, 2.0), Complex64::new(3.0, -1.0)])
                .unwrap()
                .into_dyn(),
            _ => unreachable!(),
        };
        let gathered = apply(&simple_gather(), &mut e, [&input, &idx]).unwrap();
        assert_eq!(gathered.dtype(), dtype);
        let starts = Tensor::new([1], &[0_i64]).unwrap().into_dyn();
        let sliced = apply(
            &DynamicSlice {
                slice_sizes: vec![1],
            },
            &mut e,
            [&input, &starts],
        )
        .unwrap();
        assert_eq!(sliced.dtype(), dtype);
    }

    let z = Tensor::new([2], &[Complex64::new(1.0, 2.0), Complex64::new(3.0, -4.0)])
        .unwrap()
        .into_dyn();
    let out = apply(
        &simple_gather(),
        &mut e,
        [Input::from(&z).conj(), Input::from(&idx)],
    )
    .unwrap();
    assert_eq!(
        logical::<Complex64>(&out),
        [Complex64::new(3.0, 4.0), Complex64::new(1.0, -2.0)]
    );
}

#[test]
fn plan_ops_write_noncanonical_compact_destinations() {
    let mut e = engine();
    let noncanonical = || Layout::new(&[2, 1, 3], &[1, 7, 2], 0).unwrap();
    let operand = Tensor::new([2, 1, 3], &[1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0])
        .unwrap()
        .into_dyn();

    let index = Tensor::new([2, 1], &[0_i64, 1]).unwrap().into_dyn();
    let gather = Gather {
        offset_dims: vec![1, 2],
        collapsed_slice_dims: vec![0],
        start_index_map: vec![0],
        index_vector_dim: 1,
        slice_sizes: vec![1, 1, 3],
    };
    let expected = apply(&gather, &mut e, [&operand, &index]).unwrap();
    let mut dest = destination(noncanonical(), vec![0.0; 6]);
    run_into(&gather, &mut e, [&operand, &index], from_mut(&mut dest)).unwrap();
    assert_eq!(logical::<f64>(&dest), logical::<f64>(&expected));

    let zeros = Tensor::new([2, 1, 3], &[0.0_f64; 6]).unwrap().into_dyn();
    let indices = Tensor::new([2, 3], &[0_i64, 0, 0, 1, 0, 2])
        .unwrap()
        .into_dyn();
    let updates = Tensor::new([2], &[5.0_f64, 6.0]).unwrap().into_dyn();
    let scatter = Scatter {
        update_window_dims: vec![],
        inserted_window_dims: vec![0, 1, 2],
        scatter_dims_to_operand_dims: vec![0, 1, 2],
        index_vector_dim: 1,
    };
    let expected = apply(&scatter, &mut e, [&zeros, &indices, &updates]).unwrap();
    let mut dest = destination(noncanonical(), vec![0.0; 6]);
    run_into(
        &scatter,
        &mut e,
        [&zeros, &indices, &updates],
        from_mut(&mut dest),
    )
    .unwrap();
    assert_eq!(logical::<f64>(&dest), logical::<f64>(&expected));

    let starts = Tensor::new([3], &[0_i64, 0, 0]).unwrap().into_dyn();
    let slice = DynamicSlice {
        slice_sizes: vec![2, 1, 3],
    };
    let expected = apply(&slice, &mut e, [&operand, &starts]).unwrap();
    let mut dest = destination(noncanonical(), vec![0.0; 6]);
    run_into(&slice, &mut e, [&operand, &starts], from_mut(&mut dest)).unwrap();
    assert_eq!(logical::<f64>(&dest), logical::<f64>(&expected));

    let update = Tensor::new([2, 1, 3], &[7.0_f64, 8.0, 9.0, 10.0, 11.0, 12.0])
        .unwrap()
        .into_dyn();
    let starts = Tensor::new([3], &[0_i64, 0, 0]).unwrap().into_dyn();
    let expected = apply(&DynamicUpdateSlice, &mut e, [&operand, &update, &starts]).unwrap();
    let mut dest = destination(noncanonical(), vec![0.0; 6]);
    run_into(
        &DynamicUpdateSlice,
        &mut e,
        [&operand, &update, &starts],
        from_mut(&mut dest),
    )
    .unwrap();
    assert_eq!(logical::<f64>(&dest), logical::<f64>(&expected));
}

#[test]
fn zero_size_inputs_complete_empty_indexing_outputs() {
    let mut e = engine();
    let empty_rows = Tensor::new([0, 4], &[] as &[f64]).unwrap().into_dyn();
    for (out, dims) in [
        (
            apply(
                &IndexSelect {
                    axis: 0,
                    positions: vec![],
                },
                &mut e,
                [&empty_rows],
            )
            .unwrap(),
            vec![0, 4],
        ),
        (
            apply(
                &TakeAxis {
                    axis: 0,
                    indices: vec![],
                },
                &mut e,
                [&empty_rows],
            )
            .unwrap(),
            vec![0, 4],
        ),
        (
            apply(&TakeRows { rows: vec![] }, &mut e, [&empty_rows]).unwrap(),
            vec![0, 4],
        ),
        (
            apply(
                &TakeBlock {
                    rows: vec![],
                    cols: vec![0],
                },
                &mut e,
                [&empty_rows],
            )
            .unwrap(),
            vec![0, 1],
        ),
    ] {
        assert_eq!(out.layout().dims(), &dims[..]);
        assert!(logical::<f64>(&out).is_empty());
    }
    let empty_cols = Tensor::new([2, 0], &[] as &[f64]).unwrap().into_dyn();
    let out = apply(&TakeCols { cols: vec![] }, &mut e, [&empty_cols]).unwrap();
    assert_eq!(out.layout().dims(), &[2, 0]);
    assert!(logical::<f64>(&out).is_empty());

    let operand = Tensor::new([0, 2], &[] as &[f64]).unwrap().into_dyn();
    let indices = Tensor::new([0, 2], &[] as &[i64]).unwrap().into_dyn();
    let out = apply(&TakeAlongAxis { axis: 0 }, &mut e, [&operand, &indices]).unwrap();
    assert_eq!(out.layout().dims(), &[0, 2]);
    assert!(logical::<f64>(&out).is_empty());

    let operand = Tensor::new([3, 0], &[] as &[f64]).unwrap().into_dyn();
    let indices = Tensor::new([1, 0], &[] as &[i64]).unwrap().into_dyn();
    let out = apply(&TakeAlongAxis { axis: 0 }, &mut e, [&operand, &indices]).unwrap();
    assert_eq!(out.layout().dims(), &[1, 0]);
    assert!(logical::<f64>(&out).is_empty());

    let operand = Tensor::new([2, 0], &[] as &[f64]).unwrap().into_dyn();
    let indices = Tensor::new([2, 0], &[] as &[i64]).unwrap().into_dyn();
    let out = apply(&TakeAlongAxis { axis: 1 }, &mut e, [&operand, &indices]).unwrap();
    assert_eq!(out.layout().dims(), &[2, 0]);
    assert!(logical::<f64>(&out).is_empty());
}

#[test]
fn collect_indices_handles_extreme_strides_without_overflow() {
    let mut e = engine();
    let operand = Tensor::new([3], &[10.0_f64, 20.0, 30.0])
        .unwrap()
        .into_dyn();

    let layout = Layout::new(&[1], &[isize::MAX], 1).unwrap();
    let indices = Tensor::from_host_buffer(layout, vec![0_i64, 2].into())
        .ok()
        .unwrap()
        .into_dyn();
    let out = apply(&TakeAlongAxis { axis: 0 }, &mut e, [&operand, &indices]).unwrap();
    assert_eq!(logical::<f64>(&out), [30.0]);

    let layout = Layout::new(&[1], &[isize::MAX], 1).unwrap();
    let indices = Tensor::from_host_buffer(layout, vec![0.0_f64, 2.0].into())
        .ok()
        .unwrap()
        .into_dyn();
    let out = apply(&simple_gather(), &mut e, [&operand, &indices]).unwrap();
    assert_eq!(logical::<f64>(&out), [30.0]);

    let layout = Layout::new(&[1], &[isize::MIN], 0).unwrap();
    let indices = Tensor::from_host_buffer(layout, vec![2_i64].into())
        .ok()
        .unwrap()
        .into_dyn();
    let out = apply(&TakeAlongAxis { axis: 0 }, &mut e, [&operand, &indices]).unwrap();
    assert_eq!(logical::<f64>(&out), [30.0]);
}

#[test]
fn indexing_constructors_are_public() {
    assert_eq!(Gather::new([], [0], [0], 1, [1]).slice_sizes, vec![1]);
    assert_eq!(Scatter::new([], [0], [0], 1).index_vector_dim, 1);
    assert_eq!(DynamicSlice::new([2]).slice_sizes, vec![2]);
    assert_eq!(IndexSelect::new(-1, [0]).axis, -1);
    assert_eq!(TakeAxis::new(1, [2]).indices, vec![2]);
    assert_eq!(TakeRows::new([3]).rows, vec![3]);
    assert_eq!(TakeCols::new([4]).cols, vec![4]);
    let block = TakeBlock::new([1], [2]);
    assert_eq!(block.rows, vec![1]);
    assert_eq!(block.cols, vec![2]);
    assert_eq!(TakeAlongAxis::new(-1).axis, -1);
}

#[test]
fn scatter_and_dynamic_update_cover_float_indices_and_windows() {
    let mut e = engine();
    let base = Tensor::new([4], &[0.0_f64; 4]).unwrap().into_dyn();
    let updates = Tensor::new([2], &[5.0_f64, 6.0]).unwrap().into_dyn();
    let config = Scatter {
        update_window_dims: vec![],
        inserted_window_dims: vec![0],
        scatter_dims_to_operand_dims: vec![0],
        index_vector_dim: 1,
    };
    for indices in [
        Tensor::new([2, 1], &[1.0_f32, 3.0]).unwrap().into_dyn(),
        Tensor::new([2, 1], &[1.0_f64, 3.0]).unwrap().into_dyn(),
    ] {
        let out = apply(&config, &mut e, [&base, &indices, &updates]).unwrap();
        assert_eq!(logical::<f64>(&out), [0.0, 5.0, 0.0, 6.0]);
    }
    for bad in [
        Tensor::new([2, 1], &[1.5_f32, 3.0]).unwrap().into_dyn(),
        Tensor::new([2, 1], &[f64::NAN, 3.0]).unwrap().into_dyn(),
    ] {
        assert!(apply(&config, &mut e, [&base, &bad, &updates]).is_err());
    }

    let operand = Tensor::new([3], &[1.0_f64, 2.0, 3.0]).unwrap().into_dyn();
    let indices = Tensor::new([1], &[1_i64]).unwrap().into_dyn();
    let updates = Tensor::new([2], &[10.0_f64, 20.0]).unwrap().into_dyn();
    let window = Scatter {
        update_window_dims: vec![0],
        inserted_window_dims: vec![],
        scatter_dims_to_operand_dims: vec![0],
        index_vector_dim: 0,
    };
    let out = apply(&window, &mut e, [&operand, &indices, &updates]).unwrap();
    assert_eq!(logical::<f64>(&out), [1.0, 12.0, 23.0]);
    let too_large = Tensor::new([4], &[1.0_f64; 4]).unwrap().into_dyn();
    assert!(apply(&window, &mut e, [&operand, &indices, &too_large]).is_err());

    let operand = Tensor::new([5], &[10.0_f64, 11.0, 12.0, 13.0, 14.0])
        .unwrap()
        .into_dyn();
    let update = Tensor::new([3], &[1.0_f64, 2.0, 3.0]).unwrap().into_dyn();
    for starts in [
        Tensor::new([1], &[4.0_f32]).unwrap().into_dyn(),
        Tensor::new([1], &[4.0_f64]).unwrap().into_dyn(),
    ] {
        let out = apply(&DynamicUpdateSlice, &mut e, [&operand, &update, &starts]).unwrap();
        assert_eq!(logical::<f64>(&out), [10.0, 11.0, 1.0, 2.0, 3.0]);
    }
    let too_large = Tensor::new([6], &[0.0_f64; 6]).unwrap().into_dyn();
    let starts = Tensor::new([1], &[0_i64]).unwrap().into_dyn();
    assert!(apply(&DynamicUpdateSlice, &mut e, [&operand, &too_large, &starts]).is_err());
}

#[test]
fn indexing_ops_reject_invalid_configurations_and_shapes() {
    let mut e = engine();
    let operand = Tensor::new([5], &[0.0_f64; 5]).unwrap().into_dyn();
    let index = Tensor::new([3, 1], &[0_i64, 1, 2]).unwrap().into_dyn();
    for bad in [
        Gather {
            offset_dims: vec![],
            collapsed_slice_dims: vec![0],
            start_index_map: vec![0],
            index_vector_dim: 1,
            slice_sizes: vec![1, 1],
        },
        Gather {
            offset_dims: vec![],
            collapsed_slice_dims: vec![0, 0],
            start_index_map: vec![0],
            index_vector_dim: 1,
            slice_sizes: vec![1],
        },
        Gather {
            offset_dims: vec![0],
            collapsed_slice_dims: vec![],
            start_index_map: vec![0],
            index_vector_dim: 1,
            slice_sizes: vec![6],
        },
        Gather {
            offset_dims: vec![0, 1],
            collapsed_slice_dims: vec![0],
            start_index_map: vec![0],
            index_vector_dim: 1,
            slice_sizes: vec![1],
        },
        Gather {
            offset_dims: vec![],
            collapsed_slice_dims: vec![0],
            start_index_map: vec![0],
            index_vector_dim: 3,
            slice_sizes: vec![1],
        },
    ] {
        assert!(apply(&bad, &mut e, [&operand, &index]).is_err());
    }
    let bad_index = Tensor::new([1, 1], &[1.5_f32]).unwrap().into_dyn();
    assert!(apply(&simple_gather(), &mut e, [&operand, &bad_index]).is_err());

    let operand = Tensor::new([3, 3], &[0.0_f64; 9]).unwrap().into_dyn();
    let index = Tensor::new([3, 2], &[0_i64, 0, 1, 1, 2, 2])
        .unwrap()
        .into_dyn();
    let updates = Tensor::new([3], &[1.0_f64; 3]).unwrap().into_dyn();
    for bad in [
        Scatter {
            update_window_dims: vec![],
            inserted_window_dims: vec![0, 0],
            scatter_dims_to_operand_dims: vec![0, 1],
            index_vector_dim: 1,
        },
        Scatter {
            update_window_dims: vec![],
            inserted_window_dims: vec![0, 1],
            scatter_dims_to_operand_dims: vec![0, 0],
            index_vector_dim: 1,
        },
        Scatter {
            update_window_dims: vec![],
            inserted_window_dims: vec![0, 1],
            scatter_dims_to_operand_dims: vec![0, 1],
            index_vector_dim: 3,
        },
    ] {
        assert!(apply(&bad, &mut e, [&operand, &index, &updates]).is_err());
    }
    let bad_updates = Tensor::new([2], &[1.0_f64; 2]).unwrap().into_dyn();
    assert!(apply(
        &Scatter {
            update_window_dims: vec![],
            inserted_window_dims: vec![0, 1],
            scatter_dims_to_operand_dims: vec![0, 1],
            index_vector_dim: 1,
        },
        &mut e,
        [&operand, &index, &bad_updates]
    )
    .is_err());

    let operand = Tensor::new([4, 4], &[0.0_f64; 16]).unwrap().into_dyn();
    let starts = Tensor::new([2], &[0_i64, 0]).unwrap().into_dyn();
    assert!(apply(
        &DynamicSlice {
            slice_sizes: vec![2],
        },
        &mut e,
        [&operand, &starts]
    )
    .is_err());
    let operand = Tensor::new([4], &[0.0_f64; 4]).unwrap().into_dyn();
    let starts = Tensor::new([2], &[0_i64, 0]).unwrap().into_dyn();
    assert!(apply(
        &DynamicSlice {
            slice_sizes: vec![2],
        },
        &mut e,
        [&operand, &starts]
    )
    .is_err());
    assert!(apply(
        &DynamicUpdateSlice,
        &mut e,
        [
            &operand,
            &Tensor::new([2], &[1.0_f64, 2.0]).unwrap().into_dyn(),
            &Tensor::new([1], &[true]).unwrap().into_dyn()
        ]
    )
    .is_err());
    assert!(apply(
        &DynamicUpdateSlice,
        &mut e,
        [
            &operand,
            &Tensor::new([1, 2], &[1.0_f64, 2.0]).unwrap().into_dyn(),
            &Tensor::new([1], &[0_i64]).unwrap().into_dyn()
        ]
    )
    .is_err());
    assert!(apply(
        &DynamicUpdateSlice,
        &mut e,
        [
            &operand,
            &Tensor::new([2], &[1_i64, 2]).unwrap().into_dyn(),
            &Tensor::new([1], &[0_i64]).unwrap().into_dyn()
        ]
    )
    .is_err());

    let operand = Tensor::new([2, 3], &[0.0_f64; 6]).unwrap().into_dyn();
    let index = Tensor::new([1, 2], &[0_i64, 1]).unwrap().into_dyn();
    let out = apply(&TakeAlongAxis { axis: 1 }, &mut e, [&operand, &index]).unwrap();
    assert_eq!(out.layout().dims(), &[2, 2]);
    let bad = Tensor::new([3, 2], &[0_i64; 6]).unwrap().into_dyn();
    assert!(apply(&TakeAlongAxis { axis: 1 }, &mut e, [&operand, &bad]).is_err());
    let index = Tensor::new([2, 2], &[0_i64; 4]).unwrap().into_dyn();
    assert!(apply(&TakeAlongAxis { axis: 1 }, &mut e, [&operand, &index]).is_ok());
    let one = Tensor::new([1], &[0_i64]).unwrap().into_dyn();
    assert!(apply(&TakeAlongAxis { axis: 0 }, &mut e, [&operand, &one]).is_err());
    assert!(matches!(
        apply(&TakeAlongAxis { axis: 0 }, &mut e, [&operand]),
        Err(Error::Shape)
    ));
}
