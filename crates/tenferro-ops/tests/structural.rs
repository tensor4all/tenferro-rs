mod common;

use common::{destination, layouts, logical, padded};
use num_complex::{Complex32, Complex64};
use std::slice::from_mut;
use tenferro_core::{
    layout::Layout,
    op::{apply, run_into, run_into_with_modes, Error, Input},
    target::{Coeff, TargetMode},
    tensor::{DType, Tensor},
};
use tenferro_cpu::one_route::serial;
use tenferro_route_ops::{
    BroadcastInDim, Concatenate, EmbedDiag, ExpandDims, ExtractDiag, MoveAxis, Pad, Reshape,
    Reverse, Slice, SliceAxis, Squeeze, Stack, Transpose, Tril, Triu,
};

fn engine() -> tenferro_core::engine::Engine {
    serial()
}

#[test]
fn reshape_handles_layouts_scalars_and_errors() {
    let mut e = engine();
    let x = Tensor::new([2, 3], &[1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0])
        .unwrap()
        .into_dyn();
    let y = apply(&Reshape::new([3, 2]), &mut e, [&x]).unwrap();
    assert_eq!(y.layout().dims(), &[3, 2]);
    assert_eq!(logical::<f64>(&y), [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);

    for operand in layouts(&[1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0]) {
        let flat = apply(&Reshape::new([6]), &mut e, [&operand]).unwrap();
        assert_eq!(logical::<f64>(&flat), [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    }

    let scalar = Tensor::new([], &[7.0_f64]).unwrap().into_dyn();
    let vector = apply(&Reshape::new([1]), &mut e, [&scalar]).unwrap();
    assert_eq!(vector.layout().dims(), &[1]);
    assert_eq!(logical::<f64>(&vector), [7.0]);

    assert!(matches!(
        apply(&Reshape::new([4]), &mut e, [&x]),
        Err(Error::Shape)
    ));
}

#[test]
fn transpose_and_moveaxis_cover_signed_axes_and_errors() {
    let mut e = engine();
    let x = Tensor::new([2, 3], &[1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0])
        .unwrap()
        .into_dyn();
    let tr = apply(&Transpose::new([1, 0]), &mut e, [&x]).unwrap();
    assert_eq!(tr.layout().dims(), &[3, 2]);
    assert_eq!(logical::<f64>(&tr), [1.0, 3.0, 5.0, 2.0, 4.0, 6.0]);

    let signed = apply(&Transpose::new([-1, -2]), &mut e, [&x]).unwrap();
    assert_eq!(logical::<f64>(&signed), logical::<f64>(&tr));
    assert!(matches!(
        apply(&Transpose::new([0, 0]), &mut e, [&x]),
        Err(Error::Shape)
    ));
    assert!(matches!(
        apply(&Transpose::new([0]), &mut e, [&x]),
        Err(Error::Shape)
    ));

    let cube = Tensor::new([2, 3, 4], &(0..24).map(|v| v as f64).collect::<Vec<_>>())
        .unwrap()
        .into_dyn();
    let moved = apply(
        &MoveAxis {
            source: vec![0],
            destination: vec![-1],
        },
        &mut e,
        [&cube],
    )
    .unwrap();
    assert_eq!(moved.layout().dims(), &[3, 4, 2]);
    let expected = apply(&Transpose::new([1, 2, 0]), &mut e, [&cube]).unwrap();
    assert_eq!(logical::<f64>(&moved), logical::<f64>(&expected));
    assert!(apply(
        &MoveAxis {
            source: vec![0, 0],
            destination: vec![1, 2],
        },
        &mut e,
        [&cube]
    )
    .is_err());
    assert!(apply(
        &MoveAxis {
            source: vec![0, 1],
            destination: vec![0],
        },
        &mut e,
        [&cube]
    )
    .is_err());
}

#[test]
fn broadcast_in_dim_repeats_scalars_and_unit_axes() {
    let mut e = engine();
    let scalar = Tensor::new([], &[5.0_f64]).unwrap().into_dyn();
    let broadcast = apply(
        &BroadcastInDim {
            shape: vec![3],
            dims: vec![],
        },
        &mut e,
        [&scalar],
    )
    .unwrap();
    assert_eq!(logical::<f64>(&broadcast), [5.0, 5.0, 5.0]);

    let v = Tensor::new([3], &[1.0_f64, 2.0, 3.0]).unwrap().into_dyn();
    let m = apply(
        &BroadcastInDim {
            shape: vec![3, 2],
            dims: vec![0],
        },
        &mut e,
        [&v],
    )
    .unwrap();
    assert_eq!(m.layout().dims(), &[3, 2]);
    assert_eq!(logical::<f64>(&m), [1.0, 2.0, 3.0, 1.0, 2.0, 3.0]);

    let row = Tensor::new([1, 3], &[1.0_f64, 2.0, 3.0])
        .unwrap()
        .into_dyn();
    let repeated = apply(
        &BroadcastInDim {
            shape: vec![2, 3],
            dims: vec![0, 1],
        },
        &mut e,
        [&row],
    )
    .unwrap();
    assert_eq!(logical::<f64>(&repeated), [1.0, 1.0, 2.0, 2.0, 3.0, 3.0]);

    assert!(apply(
        &BroadcastInDim {
            shape: vec![2, 3],
            dims: vec![0, 0],
        },
        &mut e,
        [&row]
    )
    .is_err());
    assert!(apply(
        &BroadcastInDim {
            shape: vec![2],
            dims: vec![0],
        },
        &mut e,
        [&v]
    )
    .is_err());
}

#[test]
fn expand_dims_and_squeeze_follow_the_array_api() {
    let mut e = engine();
    let x = Tensor::new([2, 3], &[0.0_f64; 6]).unwrap().into_dyn();
    let expanded = apply(&ExpandDims::new([0, -1]), &mut e, [&x]).unwrap();
    assert_eq!(expanded.layout().dims(), &[1, 2, 3, 1]);
    let scalar = Tensor::new([], &[3.0_f64]).unwrap().into_dyn();
    assert_eq!(
        apply(&ExpandDims::new([-1]), &mut e, [&scalar])
            .unwrap()
            .layout()
            .dims(),
        &[1]
    );
    assert!(apply(&ExpandDims::new([3]), &mut e, [&x]).is_err());
    assert!(apply(&ExpandDims::new([0, -4]), &mut e, [&x]).is_err());

    let unit = Tensor::new([1, 2, 1], &[1.0_f64, 2.0]).unwrap().into_dyn();
    let squeezed = apply(&Squeeze::new([0, -1]), &mut e, [&unit]).unwrap();
    assert_eq!(squeezed.layout().dims(), &[2]);
    assert_eq!(logical::<f64>(&squeezed), [1.0, 2.0]);
    assert_eq!(
        apply(&Squeeze::new([]), &mut e, [&x])
            .unwrap()
            .layout()
            .dims(),
        &[2, 3]
    );
    assert!(apply(&Squeeze::new([0]), &mut e, [&x]).is_err());
    assert!(apply(&Squeeze::new([0, -2]), &mut e, [&x]).is_err());
    assert!(apply(&Squeeze::new([1]), &mut e, [&scalar]).is_err());
}

#[test]
fn slice_slice_axis_and_reverse_match_the_old_cpu_cases() {
    let mut e = engine();
    let input = Tensor::new(
        [4, 4],
        &(1..=16).map(|value| value as f64).collect::<Vec<_>>(),
    )
    .unwrap()
    .into_dyn();
    let sliced = apply(
        &Slice {
            starts: vec![1, 1],
            limits: vec![3, 3],
            strides: vec![1, 1],
        },
        &mut e,
        [&input],
    )
    .unwrap();
    assert_eq!(sliced.layout().dims(), &[2, 2]);
    assert_eq!(logical::<f64>(&sliced), [6.0, 7.0, 10.0, 11.0]);

    let strided = apply(
        &Slice {
            starts: vec![0, 0],
            limits: vec![4, 3],
            strides: vec![2, 2],
        },
        &mut e,
        [&input],
    )
    .unwrap();
    assert_eq!(logical::<f64>(&strided), [1.0, 3.0, 9.0, 11.0]);

    let axis = apply(&SliceAxis::new(-1, 1..3), &mut e, [&input]).unwrap();
    assert_eq!(axis.layout().dims(), &[4, 2]);
    assert_eq!(
        logical::<f64>(&axis),
        [5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0]
    );

    for bad in [
        Slice {
            starts: vec![0],
            limits: vec![2, 2],
            strides: vec![1],
        },
        Slice {
            starts: vec![0],
            limits: vec![5],
            strides: vec![1],
        },
        Slice {
            starts: vec![2],
            limits: vec![1],
            strides: vec![1],
        },
        Slice {
            starts: vec![0],
            limits: vec![2],
            strides: vec![0],
        },
    ] {
        assert!(apply(&bad, &mut e, [&input]).is_err());
    }
    assert!(apply(&SliceAxis::new(0, 2..5), &mut e, [&input]).is_err());

    let matrix = Tensor::new([2, 3], &[1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0])
        .unwrap()
        .into_dyn();
    let reversed = apply(&Reverse::new([0]), &mut e, [&matrix]).unwrap();
    assert_eq!(logical::<f64>(&reversed), [2.0, 1.0, 4.0, 3.0, 6.0, 5.0]);
    let both = apply(&Reverse::new([-2, -1]), &mut e, [&matrix]).unwrap();
    assert_eq!(logical::<f64>(&both), [6.0, 5.0, 4.0, 3.0, 2.0, 1.0]);
    let ints = Tensor::new([3], &[1_i64, 2, 3]).unwrap().into_dyn();
    assert_eq!(
        logical::<i64>(&apply(&Reverse::new([0]), &mut e, [&ints]).unwrap()),
        [3, 2, 1]
    );
    assert!(apply(&Reverse::new([2]), &mut e, [&matrix]).is_err());
}

#[test]
fn concatenate_and_stack_pack_and_validate_inputs() {
    let mut e = engine();
    let a = Tensor::new([2, 1], &[1.0_f64, 2.0]).unwrap().into_dyn();
    let b = Tensor::new([2, 1], &[3.0_f64, 4.0]).unwrap().into_dyn();
    let c = Tensor::new([2, 1], &[5.0_f64, 6.0]).unwrap().into_dyn();
    let joined = apply(&Concatenate::new(1), &mut e, [&a, &b, &c]).unwrap();
    assert_eq!(joined.layout().dims(), &[2, 3]);
    assert_eq!(logical::<f64>(&joined), [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    assert!(apply(&Concatenate::new(2), &mut e, [&a, &b]).is_err());
    assert!(apply(
        &Concatenate::new(0),
        &mut e,
        [
            &a,
            &Tensor::new([2, 2], &[1.0_f64, 2.0, 3.0, 4.0])
                .unwrap()
                .into_dyn()
        ]
    )
    .is_err());
    assert!(apply(
        &Concatenate::new(0),
        &mut e,
        [&a, &Tensor::new([2, 1], &[1_i64, 2]).unwrap().into_dyn()]
    )
    .is_err());

    let s0 = Tensor::new([], &[1.0_f64]).unwrap().into_dyn();
    let s1 = Tensor::new([], &[2.0_f64]).unwrap().into_dyn();
    let scalars = apply(&Stack::new(-1), &mut e, [&s0, &s1]).unwrap();
    assert_eq!(scalars.layout().dims(), &[2]);
    assert_eq!(logical::<f64>(&scalars), [1.0, 2.0]);

    let v0 = Tensor::new([2], &[1.0_f64, 2.0]).unwrap().into_dyn();
    let v1 = Tensor::new([2], &[3.0_f64, 4.0]).unwrap().into_dyn();
    let vectors = apply(&Stack::new(-1), &mut e, [&v0, &v1]).unwrap();
    assert_eq!(vectors.layout().dims(), &[2, 2]);
    assert_eq!(logical::<f64>(&vectors), [1.0, 2.0, 3.0, 4.0]);
    let m0 = Tensor::new([2, 1], &[1.0_f64, 2.0]).unwrap().into_dyn();
    let m1 = Tensor::new([2, 1], &[3.0_f64, 4.0]).unwrap().into_dyn();
    let matrices = apply(&Stack::new(-1), &mut e, [&m0, &m1]).unwrap();
    assert_eq!(matrices.layout().dims(), &[2, 1, 2]);
    assert!(apply(&Stack::new(0), &mut e, [&v0, &m0]).is_err());
    assert!(apply(&Stack::new(2), &mut e, [&v0, &v1]).is_err());
}

#[test]
fn pad_supports_interior_signed_cropping_and_overflow_checks() {
    let mut e = engine();
    let x = Tensor::new([2, 3], &[1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0])
        .unwrap()
        .into_dyn();
    let padded_op = apply(
        &Pad {
            edge_padding_low: vec![1, 1],
            edge_padding_high: vec![1, 1],
            interior_padding: vec![0, 0],
        },
        &mut e,
        [&x],
    )
    .unwrap();
    assert_eq!(padded_op.layout().dims(), &[4, 5]);
    let values = logical::<f64>(&padded_op);
    assert_eq!(values[5], 1.0);
    assert_eq!(values[6], 2.0);
    assert_eq!(values[9], 3.0);
    assert_eq!(values[14], 6.0);
    assert_eq!(values[0], 0.0);
    assert_eq!(values[19], 0.0);

    let v = Tensor::new([2], &[1.0_f64, 2.0]).unwrap().into_dyn();
    let spaced = apply(
        &Pad {
            edge_padding_low: vec![1],
            edge_padding_high: vec![1],
            interior_padding: vec![1],
        },
        &mut e,
        [&v],
    )
    .unwrap();
    assert_eq!(logical::<f64>(&spaced), [0.0, 1.0, 0.0, 2.0, 0.0]);

    let five = Tensor::new([5], &[1.0_f64, 2.0, 3.0, 4.0, 5.0])
        .unwrap()
        .into_dyn();
    for (low, high, expected) in [
        (-2, 0, vec![3.0, 4.0, 5.0]),
        (0, -2, vec![1.0, 2.0, 3.0]),
        (-1, -1, vec![2.0, 3.0, 4.0]),
    ] {
        let out = apply(
            &Pad {
                edge_padding_low: vec![low],
                edge_padding_high: vec![high],
                interior_padding: vec![0],
            },
            &mut e,
            [&five],
        )
        .unwrap();
        assert_eq!(logical::<f64>(&out), expected);
    }
    let extreme = apply(
        &Pad {
            edge_padding_low: vec![i64::MAX],
            edge_padding_high: vec![i64::MIN],
            interior_padding: vec![0],
        },
        &mut e,
        [&v],
    )
    .unwrap();
    assert_eq!(logical::<f64>(&extreme), [0.0]);

    for bad in [
        Pad {
            edge_padding_low: vec![0, 0],
            edge_padding_high: vec![0],
            interior_padding: vec![0],
        },
        Pad {
            edge_padding_low: vec![0],
            edge_padding_high: vec![0],
            interior_padding: vec![-1],
        },
        Pad {
            edge_padding_low: vec![i64::MAX],
            edge_padding_high: vec![1],
            interior_padding: vec![0],
        },
    ] {
        assert!(apply(&bad, &mut e, [&v]).is_err());
    }
}

#[test]
fn diagonals_triangles_and_bool_dtypes() {
    let mut e = engine();
    let square = Tensor::new([3, 3], &[1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0])
        .unwrap()
        .into_dyn();
    let d = apply(&ExtractDiag::new(0, 1), &mut e, [&square]).unwrap();
    assert_eq!(logical::<f64>(&d), [1.0, 5.0, 9.0]);

    let cube = Tensor::new([2, 3, 3], &(1..=18).map(|x| x as f64).collect::<Vec<_>>())
        .unwrap()
        .into_dyn();
    let diag = apply(&ExtractDiag::new(1, 2), &mut e, [&cube]).unwrap();
    assert_eq!(diag.layout().dims(), &[2, 3]);
    assert_eq!(logical::<f64>(&diag), [1.0, 2.0, 9.0, 10.0, 17.0, 18.0]);
    let reversed = apply(&ExtractDiag::new(2, 0), &mut e, [&cube]).unwrap();
    assert_eq!(reversed.layout().dims(), &[3, 2]);
    assert_eq!(logical::<f64>(&reversed), [1.0, 3.0, 5.0, 8.0, 10.0, 12.0]);
    assert!(apply(&ExtractDiag::new(0, 0), &mut e, [&square]).is_err());
    assert!(apply(&ExtractDiag::new(0, 3), &mut e, [&square]).is_err());

    let v = Tensor::new([3], &[1.0_f64, 2.0, 3.0]).unwrap().into_dyn();
    let embedded = apply(&EmbedDiag::new(0, 1), &mut e, [&v]).unwrap();
    assert_eq!(embedded.layout().dims(), &[3, 3]);
    assert_eq!(
        logical::<f64>(&embedded),
        [1.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 3.0]
    );

    let lower = apply(&Tril { k: 0 }, &mut e, [&square]).unwrap();
    assert_eq!(
        logical::<f64>(&lower),
        [1.0, 2.0, 3.0, 0.0, 5.0, 6.0, 0.0, 0.0, 9.0]
    );
    let upper = apply(&Triu { k: 0 }, &mut e, [&square]).unwrap();
    assert_eq!(
        logical::<f64>(&upper),
        [1.0, 0.0, 0.0, 4.0, 5.0, 0.0, 7.0, 8.0, 9.0]
    );
    let batched = Tensor::new([2, 3, 2], &(1..=12).map(|x| x as f64).collect::<Vec<_>>())
        .unwrap()
        .into_dyn();
    assert_eq!(
        logical::<f64>(&apply(&Tril { k: 1 }, &mut e, [&batched]).unwrap()),
        [1.0, 2.0, 3.0, 4.0, 0.0, 6.0, 7.0, 8.0, 9.0, 10.0, 0.0, 12.0]
    );
    assert_eq!(
        logical::<f64>(&apply(&Triu { k: 1 }, &mut e, [&batched]).unwrap()),
        [0.0, 0.0, 3.0, 0.0, 5.0, 6.0, 0.0, 0.0, 9.0, 0.0, 11.0, 12.0]
    );
    assert_eq!(
        logical::<f64>(&apply(&Tril { k: i64::MIN }, &mut e, [&square]).unwrap()),
        [0.0; 9]
    );
    assert_eq!(
        logical::<f64>(&apply(&Triu { k: i64::MAX }, &mut e, [&square]).unwrap()),
        [0.0; 9]
    );
    let empty = Tensor::new([2, 2, 0], &[] as &[f64]).unwrap().into_dyn();
    assert_eq!(
        apply(&Tril { k: 0 }, &mut e, [&empty])
            .unwrap()
            .layout()
            .dims(),
        &[2, 2, 0]
    );
    let vector = Tensor::new([3], &[1.0_f64, 2.0, 3.0]).unwrap().into_dyn();
    assert!(apply(&Tril { k: 0 }, &mut e, [&vector]).is_err());

    let bools = Tensor::new([2, 2], &[true, true, false, true])
        .unwrap()
        .into_dyn();
    assert_eq!(
        logical::<bool>(&apply(&Tril { k: 0 }, &mut e, [&bools]).unwrap()),
        [true, true, false, true]
    );
    assert_eq!(
        logical::<bool>(&apply(&Triu { k: 0 }, &mut e, [&bools]).unwrap()),
        [true, false, false, true]
    );
    let diag_bools = Tensor::new([2], &[true, false]).unwrap().into_dyn();
    assert_eq!(
        logical::<bool>(&apply(&EmbedDiag::new(0, 1), &mut e, [&diag_bools]).unwrap()),
        [true, false, false, false]
    );
}

#[test]
fn structural_ops_cover_all_dtypes_views_and_destinations() {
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
    for dtype in dtypes {
        let input = match dtype {
            DType::F32 => Tensor::new([2, 2], &[1.0_f32, 2.0, 3.0, 4.0])
                .unwrap()
                .into_dyn(),
            DType::F64 => Tensor::new([2, 2], &[1.0_f64, 2.0, 3.0, 4.0])
                .unwrap()
                .into_dyn(),
            DType::I32 => Tensor::new([2, 2], &[1_i32, 2, 3, 4]).unwrap().into_dyn(),
            DType::I64 => Tensor::new([2, 2], &[1_i64, 2, 3, 4]).unwrap().into_dyn(),
            DType::Bool => Tensor::new([2, 2], &[true, false, true, true])
                .unwrap()
                .into_dyn(),
            DType::C32 => Tensor::new(
                [2, 2],
                &[
                    Complex32::new(1.0, 1.0),
                    Complex32::new(2.0, 0.0),
                    Complex32::new(3.0, 0.0),
                    Complex32::new(4.0, -1.0),
                ],
            )
            .unwrap()
            .into_dyn(),
            DType::C64 => Tensor::new(
                [2, 2],
                &[
                    Complex64::new(1.0, 1.0),
                    Complex64::new(2.0, 0.0),
                    Complex64::new(3.0, 0.0),
                    Complex64::new(4.0, -1.0),
                ],
            )
            .unwrap()
            .into_dyn(),
            _ => unreachable!(),
        };
        assert_eq!(
            apply(&Transpose::new([1, 0]), &mut e, [&input])
                .unwrap()
                .dtype(),
            dtype
        );
        assert_eq!(
            apply(&Reverse::new([0]), &mut e, [&input]).unwrap().dtype(),
            dtype
        );
        assert_eq!(
            apply(
                &Slice {
                    starts: vec![0, 0],
                    limits: vec![1, 2],
                    strides: vec![1, 1],
                },
                &mut e,
                [&input]
            )
            .unwrap()
            .dtype(),
            dtype
        );
    }

    // Strided input: transpose of a transposed tensor returns the original order.
    let base = Tensor::new([2, 3], &[1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0])
        .unwrap()
        .into_dyn();
    let view = base.t();
    let back = apply(&Transpose::new([1, 0]), &mut e, [&view]).unwrap();
    assert_eq!(logical::<f64>(&back), [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);

    // Non-compact destination and combine mode are staged by the entry.
    let padded_input = padded(&[1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0], 99.0);
    let layout = Layout::new(&[3, 2], &[1, 5], 0).unwrap();
    let mut dest = Tensor::from_host_buffer(
        layout,
        vec![9.0_f64, 9.0, 9.0, 77.0, 77.0, 9.0, 9.0, 9.0].into(),
    )
    .ok()
    .unwrap()
    .into_dyn();
    run_into(
        &Transpose::new([1, 0]),
        &mut e,
        [&padded_input],
        from_mut(&mut dest),
    )
    .unwrap();
    {
        let guard = dest.map().unwrap();
        let raw = guard.host::<f64>().unwrap();
        assert_eq!(raw.data()[3], 77.0);
        assert_eq!(raw.data()[4], 77.0);
    }
    assert_eq!(logical::<f64>(&dest), [1.0, 3.0, 5.0, 2.0, 4.0, 6.0]);

    let x = Tensor::new([2, 2], &[1.0_f64, 2.0, 3.0, 4.0])
        .unwrap()
        .into_dyn();
    let mut combined = Tensor::new([2, 2], &[10.0_f64, 20.0, 30.0, 40.0])
        .unwrap()
        .into_dyn();
    let mode = TargetMode::Combine {
        alpha: Coeff::real(2.0),
        beta: Coeff::real(1.0),
    };
    run_into_with_modes(
        &Transpose::new([1, 0]),
        &mut e,
        [&x],
        from_mut(&mut combined),
        &[mode],
    )
    .unwrap();
    assert_eq!(logical::<f64>(&combined), [12.0, 26.0, 34.0, 48.0]);

    // Conjugated complex operands are honoured by the structural path.
    let z = Tensor::new([2], &[Complex64::new(1.0, 2.0), Complex64::new(3.0, -4.0)])
        .unwrap()
        .into_dyn();
    let conjugated = apply(
        &Slice {
            starts: vec![0],
            limits: vec![2],
            strides: vec![1],
        },
        &mut e,
        [Input::from(&z).conj()],
    )
    .unwrap();
    assert_eq!(
        logical::<Complex64>(&conjugated),
        [Complex64::new(1.0, -2.0), Complex64::new(3.0, 4.0)]
    );
}

#[test]
fn plan_ops_write_noncanonical_compact_destinations() {
    let mut e = engine();
    let noncanonical = || Layout::new(&[2, 1, 3], &[1, 7, 2], 0).unwrap();
    let input = Tensor::new([2, 1, 3], &[1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0])
        .unwrap()
        .into_dyn();

    let slice = Slice {
        starts: vec![0, 0, 0],
        limits: vec![2, 1, 3],
        strides: vec![1, 1, 1],
    };
    let expected = apply(&slice, &mut e, [&input]).unwrap();
    let mut dest = destination(noncanonical(), vec![0.0; 6]);
    run_into(&slice, &mut e, [&input], from_mut(&mut dest)).unwrap();
    assert_eq!(logical::<f64>(&dest), logical::<f64>(&expected));

    let reverse = Reverse::new([0]);
    let expected = apply(&reverse, &mut e, [&input]).unwrap();
    let mut dest = destination(noncanonical(), vec![0.0; 6]);
    run_into(&reverse, &mut e, [&input], from_mut(&mut dest)).unwrap();
    assert_eq!(logical::<f64>(&dest), logical::<f64>(&expected));

    let a = Tensor::new([1, 1, 3], &[1.0_f64, 2.0, 3.0])
        .unwrap()
        .into_dyn();
    let b = Tensor::new([1, 1, 3], &[4.0_f64, 5.0, 6.0])
        .unwrap()
        .into_dyn();
    let concatenate = Concatenate::new(0);
    let expected = apply(&concatenate, &mut e, [&a, &b]).unwrap();
    let mut dest = destination(noncanonical(), vec![0.0; 6]);
    run_into(&concatenate, &mut e, [&a, &b], from_mut(&mut dest)).unwrap();
    assert_eq!(logical::<f64>(&dest), logical::<f64>(&expected));

    let a = Tensor::new([1, 3], &[1.0_f64, 2.0, 3.0])
        .unwrap()
        .into_dyn();
    let b = Tensor::new([1, 3], &[4.0_f64, 5.0, 6.0])
        .unwrap()
        .into_dyn();
    let stack = Stack::new(0);
    let expected = apply(&stack, &mut e, [&a, &b]).unwrap();
    let mut dest = destination(noncanonical(), vec![0.0; 6]);
    run_into(&stack, &mut e, [&a, &b], from_mut(&mut dest)).unwrap();
    assert_eq!(logical::<f64>(&dest), logical::<f64>(&expected));

    let pad = Pad {
        edge_padding_low: vec![0, 0, 0],
        edge_padding_high: vec![0, 0, 0],
        interior_padding: vec![0, 0, 0],
    };
    let expected = apply(&pad, &mut e, [&input]).unwrap();
    let mut dest = destination(noncanonical(), vec![0.0; 6]);
    run_into(&pad, &mut e, [&input], from_mut(&mut dest)).unwrap();
    assert_eq!(logical::<f64>(&dest), logical::<f64>(&expected));

    let single = Tensor::new([1], &[7.0_f64]).unwrap().into_dyn();
    let reverse = Reverse::new([0]);
    let expected = apply(&reverse, &mut e, [&single]).unwrap();
    let mut dest = destination(Layout::new(&[1], &[99], 0).unwrap(), vec![0.0; 1]);
    run_into(&reverse, &mut e, [&single], from_mut(&mut dest)).unwrap();
    assert_eq!(logical::<f64>(&dest), logical::<f64>(&expected));
}
