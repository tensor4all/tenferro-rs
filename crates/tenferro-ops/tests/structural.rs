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
fn reshape_shape_product_overflow_border() {
    let mut e = engine();
    let huge = 1usize << (usize::BITS - 2);
    let empty = Tensor::from_host_buffer(Layout::compact(&[0]).unwrap(), Vec::<f64>::new().into())
        .ok()
        .unwrap()
        .into_dyn();
    let x = Tensor::new([2, 3], &[1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0])
        .unwrap()
        .into_dyn();

    // The checked product rejects an overflowing target shape before writing.
    assert!(matches!(
        apply(&Reshape::new([huge, 4]), &mut e, [&empty]),
        Err(Error::Shape)
    ));
    assert!(matches!(
        apply(
            &Reshape::new([1usize << (usize::BITS - 1), 2]),
            &mut e,
            [&empty]
        ),
        Err(Error::Shape)
    ));
    assert!(matches!(
        apply(&Reshape::new([huge, 4]), &mut e, [&x]),
        Err(Error::Shape)
    ));

    // A zero extent still makes the product zero even when another extent is huge.
    let zero = apply(&Reshape::new([huge, 0]), &mut e, [&empty]).unwrap();
    assert_eq!(zero.layout().dims(), &[huge, 0]);
    let guard = zero.map().unwrap();
    assert!(guard.host::<f64>().unwrap().data().is_empty());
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

fn strided_1d_f64(vals: &[f64]) -> Tensor {
    let mut buf = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        buf.push(v);
        buf.push(999.0);
    }
    Tensor::from_host_buffer(Layout::new(&[vals.len()], &[2], 0).unwrap(), buf.into())
        .ok()
        .unwrap()
        .into_dyn()
}

fn assert_f64_bits_exact(got: &[f64], want: &[f64], label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: length mismatch");
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        assert_eq!(
            g.to_bits(),
            w.to_bits(),
            "{label}[{i}]: bits {:#x} vs {:#x}",
            g.to_bits(),
            w.to_bits()
        );
    }
}

#[test]
fn slice_direct_and_cached_paths_match_fallback_bit_for_bit() {
    let mut e = engine();
    let nan1 = f64::from_bits(0x7ff8_0000_0000_0123);
    let nan2 = f64::from_bits(0xfff8_0000_0000_0456);
    let special = [
        -0.0_f64,
        0.0,
        nan1,
        f64::INFINITY,
        f64::NEG_INFINITY,
        nan2,
        f64::MIN_POSITIVE / 2.0,
        -1.5,
    ];

    // Empty, length-1, special values, boundary 1024 (direct) and 1025 (cached plan).
    for (n, start, limit, step) in [
        (0usize, 0usize, 0usize, 1usize),
        (4, 2, 2, 1),
        (1, 0, 1, 1),
        (1, 0, 1, 2),
        (8, 0, 8, 1),
        (8, 0, 8, 2),
        (8, 1, 7, 2),
        (1024, 0, 1024, 1),
        (2048, 0, 2048, 2), // out_len = 1024 (direct)
        (1025, 0, 1025, 1), // out_len = 1025 (cached plan)
        (2050, 0, 2050, 2), // out_len = 1025 (cached plan)
    ] {
        let vals: Vec<f64> = (0..n).map(|i| special[i % special.len()]).collect();
        let compact = Tensor::new([n], &vals).unwrap().into_dyn();
        let strided = strided_1d_f64(&vals);
        let op = Slice::new([start], [limit], [step]);
        let got = apply(&op, &mut e, [&compact]).unwrap();
        let want = apply(&op, &mut e, [&strided]).unwrap();
        assert_eq!(got.layout().dims(), want.layout().dims());
        assert_f64_bits_exact(
            &logical::<f64>(&got),
            &logical::<f64>(&want),
            &format!("slice n={n} {start}..{limit}:{step}"),
        );
    }

    // Verify PlanCache caches SliceKey on both small/large 1D and 2D contiguous slices,
    // and stays untouched on strided fallback inputs.
    let mut ce = engine();
    let x8 = Tensor::new([8], &special).unwrap().into_dyn();
    let _ = apply(&Slice::new([0], [8], [2]), &mut ce, [&x8]).unwrap();
    assert_eq!(ce.plan_cache().stats().cached, 1);
    assert_eq!(ce.plan_cache().stats().misses, 1);
    for _ in 0..4 {
        let _ = apply(&Slice::new([0], [8], [2]), &mut ce, [&x8]).unwrap();
    }
    assert_eq!(ce.plan_cache().stats().misses, 1);

    let x1025 = Tensor::new([1025], &vec![1.0_f64; 1025])
        .unwrap()
        .into_dyn();
    let _ = apply(&Slice::new([0], [1025], [1]), &mut ce, [&x1025]).unwrap();
    assert_eq!(ce.plan_cache().stats().cached, 2);
    assert_eq!(ce.plan_cache().stats().misses, 2);
    for _ in 0..4 {
        let _ = apply(&Slice::new([0], [1025], [1]), &mut ce, [&x1025]).unwrap();
    }
    assert_eq!(ce.plan_cache().stats().misses, 2);

    // 2D slice cached plan vs padded fallback bit-for-bit.
    let mat_vals = [-0.0_f64, nan1, 0.0, nan2, f64::NEG_INFINITY, 3.5];
    let mat = Tensor::new([2, 3], &mat_vals).unwrap().into_dyn();
    let mat_padded = padded(&mat_vals, 999.0);
    let op2d = Slice::new([0, 1], [2, 3], [1, 1]);
    let got2d = apply(&op2d, &mut ce, [&mat]).unwrap();
    assert_eq!(ce.plan_cache().stats().cached, 3);
    let want2d = apply(&op2d, &mut ce, [&mat_padded]).unwrap();
    assert_eq!(ce.plan_cache().stats().cached, 3);
    assert_f64_bits_exact(
        &logical::<f64>(&got2d),
        &logical::<f64>(&want2d),
        "slice 2d",
    );

    // Nonzero-offset contiguous sliced input + fresh and run_into destinations.
    let base = Tensor::new([10], &[9.0, 9.0, -0.0, nan1, 0.0, nan2, 1.0, 2.0, 9.0, 9.0])
        .unwrap()
        .into_dyn();
    let view = base.slice(0, 2..8, 1).unwrap();
    let op = Slice::new([0], [6], [2]);
    let expected = apply(
        &op,
        &mut ce,
        [&strided_1d_f64(&[-0.0, nan1, 0.0, nan2, 1.0, 2.0])],
    )
    .unwrap();
    let got_fresh = apply(&op, &mut ce, [&view]).unwrap();
    assert_f64_bits_exact(
        &logical::<f64>(&got_fresh),
        &logical::<f64>(&expected),
        "slice nonzero-offset fresh",
    );
    let mut dst = Tensor::new([3], &[77.0_f64; 3]).unwrap().into_dyn();
    run_into(&op, &mut ce, [&view], from_mut(&mut dst)).unwrap();
    assert_f64_bits_exact(
        &logical::<f64>(&dst),
        &logical::<f64>(&expected),
        "slice nonzero-offset run_into",
    );

    // Multi-threaded CPU engine handles both direct and cached-plan Slice.
    let pool = tenferro_cpu::Pool::builder().threads(2).build().unwrap();
    let mut par = tenferro_cpu::one_route::engine(pool);
    let x4096_vals: Vec<f64> = (0..4096).map(|i| i as f64).collect();
    let x4096 = Tensor::new([4096], &x4096_vals).unwrap().into_dyn();
    let out_par = apply(&Slice::new([0], [4096], [2]), &mut par, [&x4096]).unwrap();
    let want_par: Vec<f64> = x4096_vals.iter().step_by(2).copied().collect();
    assert_f64_bits_exact(&logical::<f64>(&out_par), &want_par, "slice parallel");
}

#[test]
fn reshape_direct_path_matches_strided_fallback_bit_for_bit() {
    let mut e = engine();
    let nan1 = f64::from_bits(0x7ff8_0000_0000_0123);
    let nan2 = f64::from_bits(0xfff8_0000_0000_0456);
    let special = [-0.0_f64, 0.0, nan1, f64::INFINITY, nan2, -2.5];

    // Empty, length-1, special values, boundary 1024 (direct) and 1025 (strided).
    for (n, target_shape) in [
        (0usize, vec![0usize, 3]),
        (1, vec![]),
        (1, vec![1, 1]),
        (6, vec![3, 2]),
        (1024, vec![32, 32]),
        (1025, vec![25, 41]),
        (2048, vec![2, 1024]),
    ] {
        let vals: Vec<f64> = (0..n).map(|i| special[i % special.len()]).collect();
        let compact = Tensor::new([n], &vals).unwrap().into_dyn();
        let strided = strided_1d_f64(&vals);
        let op = Reshape::new(target_shape.clone());
        let got = apply(&op, &mut e, [&compact]).unwrap();
        let want = apply(&op, &mut e, [&strided]).unwrap();
        assert_eq!(got.layout().dims(), target_shape.as_slice());
        assert_f64_bits_exact(
            &logical::<f64>(&got),
            &logical::<f64>(&want),
            &format!("reshape n={n} -> {target_shape:?}"),
        );
    }

    // Nonzero-offset contiguous sliced input + fresh and run_into caller destinations.
    let base = Tensor::new([8], &[9.0, -0.0, nan1, 0.0, nan2, 1.5, -2.5, 9.0])
        .unwrap()
        .into_dyn();
    let sliced = base.slice(0, 1..7, 1).unwrap();
    let op = Reshape::new([2, 3]);
    let want_vals = [-0.0, nan1, 0.0, nan2, 1.5, -2.5];
    let got_fresh = apply(&op, &mut e, [&sliced]).unwrap();
    assert_f64_bits_exact(
        &logical::<f64>(&got_fresh),
        &want_vals,
        "reshape sliced fresh",
    );
    let mut dst = Tensor::new([2, 3], &[77.0_f64; 6]).unwrap().into_dyn();
    run_into(&op, &mut e, [&sliced], from_mut(&mut dst)).unwrap();
    assert_f64_bits_exact(&logical::<f64>(&dst), &want_vals, "reshape sliced run_into");

    // Multi-threaded CPU engine handles both direct and large Reshape.
    let pool = tenferro_cpu::Pool::builder().threads(2).build().unwrap();
    let mut par = tenferro_cpu::one_route::engine(pool);
    for n in [4usize, 4096] {
        let vals: Vec<f64> = (0..n).map(|i| special[i % special.len()]).collect();
        let x = Tensor::new([n], &vals).unwrap().into_dyn();
        let out = apply(&Reshape::new([2, n / 2]), &mut par, [&x]).unwrap();
        assert_f64_bits_exact(&logical::<f64>(&out), &vals, &format!("reshape par n={n}"));
    }
}

#[test]
fn reshape_and_slice_nonzero_offset_contiguous_views() {
    let mut e = engine();
    let pool = tenferro_cpu::Pool::builder().threads(2).build().unwrap();
    let mut par = tenferro_cpu::one_route::engine(pool);

    // Reshape direct path: base [0..8], slice 2..6 (contiguous, offset 2, count 4) -> [2, 2].
    let base8 = Tensor::new([8], &[0.0_f64, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
        .unwrap()
        .into_dyn();
    let view4 = base8.slice(0, 2..6, 1).unwrap();
    assert!(view4.layout().is_contiguous());
    assert_eq!(view4.layout().offset(), 2);
    let reshaped = apply(&Reshape::new([2, 2]), &mut e, [&view4]).unwrap();
    assert_eq!(reshaped.layout().dims(), &[2, 2]);
    assert_eq!(logical::<f64>(&reshaped), [2.0, 3.0, 4.0, 5.0]);

    // Reshape 2D nonzero-offset contiguous view and large (> DIRECT_LIMIT) view.
    let base_2d_vals: Vec<f64> = (0..10).map(|i| i as f64).collect();
    let base_2d = Tensor::new([2, 5], &base_2d_vals).unwrap().into_dyn();
    let view_2d = base_2d.slice(1, 1..4, 1).unwrap();
    assert!(view_2d.layout().is_contiguous());
    assert_eq!(view_2d.layout().offset(), 2);
    let reshaped_2d = apply(&Reshape::new([3, 2]), &mut e, [&view_2d]).unwrap();
    assert_eq!(reshaped_2d.layout().dims(), &[3, 2]);
    assert_eq!(logical::<f64>(&reshaped_2d), [2.0, 3.0, 4.0, 5.0, 6.0, 7.0]);

    let big_vals: Vec<f64> = (0..1200).map(|i| i as f64).collect();
    let base_big = Tensor::new([1200], &big_vals).unwrap().into_dyn();
    let view_big = base_big.slice(0, 50..1150, 1).unwrap();
    assert!(view_big.layout().is_contiguous());
    assert_eq!(view_big.layout().offset(), 50);
    let reshaped_big = apply(&Reshape::new([10, 110]), &mut e, [&view_big]).unwrap();
    assert_eq!(reshaped_big.layout().dims(), &[10, 110]);
    assert_eq!(logical::<f64>(&reshaped_big), &big_vals[50..1150]);

    // Slice direct 1D path (step == 1 and step > 1) on nonzero-offset contiguous view.
    let base10 = Tensor::new([10], &(0..10).map(|i| i as f64).collect::<Vec<_>>())
        .unwrap()
        .into_dyn();
    let view8 = base10.slice(0, 2..10, 1).unwrap();
    assert!(view8.layout().is_contiguous());
    assert_eq!(view8.layout().offset(), 2);
    let sliced_step1 = apply(&Slice::new([1], [3], [1]), &mut e, [&view8]).unwrap();
    assert_eq!(logical::<f64>(&sliced_step1), [3.0, 4.0]);
    let sliced_step2 = apply(&Slice::new([1], [7], [2]), &mut e, [&view8]).unwrap();
    assert_eq!(logical::<f64>(&sliced_step2), [3.0, 5.0, 7.0]);

    // Slice cached-plan 1D path (out_len > DIRECT_LIMIT) on serial and parallel engines.
    let op_big = Slice::new([10], [1060], [1]);
    let sliced_big = apply(&op_big, &mut e, [&view_big]).unwrap();
    assert_eq!(logical::<f64>(&sliced_big), &big_vals[60..1110]);
    let sliced_big_par = apply(&op_big, &mut par, [&view_big]).unwrap();
    assert_eq!(logical::<f64>(&sliced_big_par), &big_vals[60..1110]);

    // Slice cached-plan 2D path on nonzero-offset contiguous view.
    let base3x5 = Tensor::new([3, 5], &(0..15).map(|i| i as f64).collect::<Vec<_>>())
        .unwrap()
        .into_dyn();
    let view3x3 = base3x5.slice(1, 1..4, 1).unwrap();
    assert!(view3x3.layout().is_contiguous());
    assert_eq!(view3x3.layout().offset(), 3);
    let sliced_2d = apply(&Slice::new([1, 1], [3, 3], [1, 1]), &mut e, [&view3x3]).unwrap();
    assert_eq!(sliced_2d.layout().dims(), &[2, 2]);
    assert_eq!(logical::<f64>(&sliced_2d), [7.0, 8.0, 10.0, 11.0]);
    let sliced_2d_par = apply(&Slice::new([1, 1], [3, 3], [1, 1]), &mut par, [&view3x3]).unwrap();
    assert_eq!(logical::<f64>(&sliced_2d_par), [7.0, 8.0, 10.0, 11.0]);
}
