//! #1858: the tensor-receiver session methods forward to the borrowed-session
//! operations unchanged. Each family compares the receiver form with the
//! session form on the same inputs.

use num_complex::Complex64;
use tenferro_cpu::CpuEngine;
use tenferro_runtime::{CoreOps, Tensor, TypedTensor};
use tenferro_tensor::{
    DotGeneralConfig, Engine, GatherConfig, PadConfig, ScatterConfig, SliceConfig, TensorRead,
};

fn t(shape: &[usize], data: Vec<f64>) -> Tensor {
    Tensor::from_vec_col_major(shape.to_vec(), data).unwrap()
}

fn same(receiver: &Tensor, session: &Tensor) {
    assert_eq!(receiver.shape(), session.shape());
    assert_eq!(receiver.dtype(), session.dtype());
    assert_eq!(
        format!("{:?}", receiver.as_slice::<f64>().ok()),
        format!("{:?}", session.as_slice::<f64>().ok())
    );
}

fn in_session<R>(f: impl FnOnce(&mut dyn Engine) -> R) -> R {
    let mut engine = CpuEngine::serial();
    f(&mut engine)
}

#[test]
fn indexing_family_matches_the_session_form() {
    let x = t(&[4], vec![1.0, 2.0, 3.0, 4.0]);
    let idx = Tensor::from_vec_col_major(vec![2, 1], vec![3_i64, 1]).unwrap();
    let gather = GatherConfig {
        offset_dims: vec![],
        collapsed_slice_dims: vec![0],
        start_index_map: vec![0],
        index_vector_dim: 1,
        slice_sizes: vec![1],
    };
    let scatter = ScatterConfig {
        update_window_dims: vec![],
        inserted_window_dims: vec![0],
        scatter_dims_to_operand_dims: vec![0],
        index_vector_dim: 1,
    };
    let updates = t(&[2], vec![9.0, 8.0]);
    let slice = SliceConfig {
        starts: vec![0],
        limits: vec![4],
        strides: vec![2],
    };
    let pad = PadConfig {
        edge_padding_low: vec![1],
        edge_padding_high: vec![0],
        interior_padding: vec![1],
    };
    let starts = Tensor::from_vec_col_major(vec![1], vec![2_i64]).unwrap();
    in_session(|s| {
        same(
            &x.gather(&idx, gather.clone(), s).unwrap(),
            &s.gather_read(
                tenferro_tensor::TensorRead::from_tensor(&x),
                tenferro_tensor::TensorRead::from_tensor(&idx),
                &gather,
            )
            .unwrap(),
        );
        same(
            &x.scatter(&idx, &updates, scatter.clone(), s).unwrap(),
            &s.scatter_read(
                tenferro_tensor::TensorRead::from_tensor(&x),
                tenferro_tensor::TensorRead::from_tensor(&idx),
                tenferro_tensor::TensorRead::from_tensor(&updates),
                &scatter,
            )
            .unwrap(),
        );
        same(
            &x.slice(slice.clone(), s).unwrap(),
            &s.slice_read(tenferro_tensor::TensorRead::from_tensor(&x), &slice)
                .unwrap(),
        );
        same(
            &x.dynamic_slice(&starts, &[2], s).unwrap(),
            &s.dynamic_slice_read(
                tenferro_tensor::TensorRead::from_tensor(&x),
                tenferro_tensor::TensorRead::from_tensor(&starts),
                &[2],
            )
            .unwrap(),
        );
        same(
            &x.pad(pad.clone(), s).unwrap(),
            &s.pad_read(tenferro_tensor::TensorRead::from_tensor(&x), &pad)
                .unwrap(),
        );
        same(
            &Tensor::concatenate(&[&x, &x], 0, s).unwrap(),
            &s.concatenate_read(
                &[
                    tenferro_tensor::TensorRead::from_tensor(&x),
                    tenferro_tensor::TensorRead::from_tensor(&x),
                ],
                0,
            )
            .unwrap(),
        );
        same(
            &x.reverse(&[0], s).unwrap(),
            &s.reverse_read(tenferro_tensor::TensorRead::from_tensor(&x), &[0])
                .unwrap(),
        );

        // The typed receivers borrow the typed tensor and must agree too.
        let tx = TypedTensor::<f64>::from_vec_col_major(vec![4], vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let typed = |out: TypedTensor<f64>| Tensor::from_typed(out);
        same(
            &typed(tx.gather(&idx, gather.clone(), s).unwrap()),
            &s.gather_read(
                tenferro_tensor::TensorRead::from_tensor(&x),
                tenferro_tensor::TensorRead::from_tensor(&idx),
                &gather,
            )
            .unwrap(),
        );
        same(
            &typed(tx.scatter(&idx, &updates, scatter.clone(), s).unwrap()),
            &s.scatter_read(
                tenferro_tensor::TensorRead::from_tensor(&x),
                tenferro_tensor::TensorRead::from_tensor(&idx),
                tenferro_tensor::TensorRead::from_tensor(&updates),
                &scatter,
            )
            .unwrap(),
        );
        same(
            &typed(tx.slice(slice.clone(), s).unwrap()),
            &s.slice_read(tenferro_tensor::TensorRead::from_tensor(&x), &slice)
                .unwrap(),
        );
        same(
            &typed(tx.dynamic_slice(&starts, &[2], s).unwrap()),
            &s.dynamic_slice_read(
                tenferro_tensor::TensorRead::from_tensor(&x),
                tenferro_tensor::TensorRead::from_tensor(&starts),
                &[2],
            )
            .unwrap(),
        );
        same(
            &typed(tx.pad(pad.clone(), s).unwrap()),
            &s.pad_read(tenferro_tensor::TensorRead::from_tensor(&x), &pad)
                .unwrap(),
        );
        same(
            &typed(TypedTensor::concatenate(&[&tx, &tx], 0, s).unwrap()),
            &s.concatenate_read(
                &[
                    tenferro_tensor::TensorRead::from_tensor(&x),
                    tenferro_tensor::TensorRead::from_tensor(&x),
                ],
                0,
            )
            .unwrap(),
        );
        same(
            &typed(tx.reverse(&[0], s).unwrap()),
            &s.reverse_read(tenferro_tensor::TensorRead::from_tensor(&x), &[0])
                .unwrap(),
        );
    });
}

#[test]
fn reduction_family_matches_the_session_form() {
    let x = t(&[2, 3], vec![1.0, -2.0, 3.0, 0.5, -1.5, 4.0]);
    let tx =
        TypedTensor::<f64>::from_vec_col_major(vec![2, 3], vec![1.0, -2.0, 3.0, 0.5, -1.5, 4.0])
            .unwrap();
    in_session(|s| {
        let read = || TensorRead::from_tensor(&x);
        for axes in [vec![0], vec![1], vec![0, 1]] {
            same(
                &x.reduce_max(Some(&axes), s).unwrap(),
                &s.reduce_max_read(
                    read(),
                    &axes.iter().map(|&a| a as usize).collect::<Vec<_>>(),
                )
                .unwrap(),
            );
            same(
                &x.reduce_min(Some(&axes), s).unwrap(),
                &s.reduce_min_read(
                    read(),
                    &axes.iter().map(|&a| a as usize).collect::<Vec<_>>(),
                )
                .unwrap(),
            );
            same(
                &x.reduce_prod(Some(&axes), s).unwrap(),
                &s.reduce_prod_read(
                    read(),
                    &axes.iter().map(|&a| a as usize).collect::<Vec<_>>(),
                )
                .unwrap(),
            );
            same(
                &x.reduce_sum_squares(Some(&axes), s).unwrap(),
                &s.reduce_sum_squares_read(
                    read(),
                    &axes.iter().map(|&a| a as usize).collect::<Vec<_>>(),
                )
                .unwrap(),
            );
            let typed = tx.reduce_max(Some(&axes), s).unwrap();
            same(
                &Tensor::from_typed(typed),
                &s.reduce_max_read(
                    read(),
                    &axes.iter().map(|&a| a as usize).collect::<Vec<_>>(),
                )
                .unwrap(),
            );
            let typed = tx.reduce_sum_squares(Some(&axes), s).unwrap();
            same(
                &Tensor::from_typed(typed),
                &s.reduce_sum_squares_read(
                    read(),
                    &axes.iter().map(|&a| a as usize).collect::<Vec<_>>(),
                )
                .unwrap(),
            );
        }
        // `None` is every axis.
        same(
            &x.reduce_prod(None, s).unwrap(),
            &s.reduce_prod_read(read(), &[0, 1]).unwrap(),
        );
        same(
            &Tensor::from_typed(tx.reduce_min(None, s).unwrap()),
            &s.reduce_min_read(read(), &[0, 1]).unwrap(),
        );
        same(
            &Tensor::from_typed(tx.reduce_prod(Some(&[]), s).unwrap()),
            &s.reduce_prod_read(read(), &[]).unwrap(),
        );
    });
}

#[test]
fn structural_family_matches_the_session_form() {
    let m = t(&[3, 3], (1..=9).map(f64::from).collect());
    let v = t(&[3], vec![1.0, 2.0, 3.0]);
    in_session(|s| {
        same(
            &v.broadcast_in_dim(&[3, 2], &[0], s).unwrap(),
            &s.broadcast_in_dim_read(TensorRead::from_tensor(&v), &[3, 2], &[0])
                .unwrap(),
        );
        for k in [-1, 0, 1] {
            same(
                &m.tril(k, s).unwrap(),
                &s.tril_read(tenferro_tensor::TensorRead::from_tensor(&m), k)
                    .unwrap(),
            );
            same(
                &m.triu(k, s).unwrap(),
                &s.triu_read(tenferro_tensor::TensorRead::from_tensor(&m), k)
                    .unwrap(),
            );
        }
        same(
            &m.extract_diag(0, 1, s).unwrap(),
            &s.extract_diagonal_read(tenferro_tensor::TensorRead::from_tensor(&m), 0, 1)
                .unwrap(),
        );
        same(
            &v.embed_diag(0, 1, s).unwrap(),
            &s.embed_diagonal_read(tenferro_tensor::TensorRead::from_tensor(&v), 0, 1)
                .unwrap(),
        );

        let tm =
            TypedTensor::<f64>::from_vec_col_major(vec![3, 3], (1..=9).map(f64::from).collect())
                .unwrap();
        let tv = TypedTensor::<f64>::from_vec_col_major(vec![3], vec![1.0, 2.0, 3.0]).unwrap();
        for k in [-1, 0, 1] {
            same(
                &Tensor::from_typed(tm.tril(k, s).unwrap()),
                &s.tril_read(tenferro_tensor::TensorRead::from_tensor(&m), k)
                    .unwrap(),
            );
            same(
                &Tensor::from_typed(tm.triu(k, s).unwrap()),
                &s.triu_read(tenferro_tensor::TensorRead::from_tensor(&m), k)
                    .unwrap(),
            );
        }
        same(
            &Tensor::from_typed(tm.extract_diag(0, 1, s).unwrap()),
            &s.extract_diagonal_read(tenferro_tensor::TensorRead::from_tensor(&m), 0, 1)
                .unwrap(),
        );
        same(
            &Tensor::from_typed(tv.embed_diag(0, 1, s).unwrap()),
            &s.embed_diagonal_read(tenferro_tensor::TensorRead::from_tensor(&v), 0, 1)
                .unwrap(),
        );
    });
}

/// #2214: the typed `take_along_axis` reads the typed tensor through the same
/// composite as the erased form, for batch-varying and broadcast index shapes.
#[test]
fn typed_take_along_axis_matches_the_erased_form() {
    let data: Vec<f64> = (0..12).map(f64::from).collect();
    let x = t(&[3, 2, 2], data.clone());
    let tx = TypedTensor::<f64>::from_vec_col_major(vec![3, 2, 2], data).unwrap();
    let batch_varying =
        Tensor::from_vec_col_major(vec![2, 2, 2], vec![2_i64, 0, 1, 1, 0, 2, 2, 2]).unwrap();
    let broadcast = Tensor::from_vec_col_major(vec![2, 1, 2], vec![1_i32, 0, 2, 2]).unwrap();
    in_session(|s| {
        for (indices, axis) in [(&batch_varying, 0), (&broadcast, 0)] {
            same(
                &Tensor::from_typed(tx.take_along_axis(indices, axis, s).unwrap()),
                &x.take_along_axis(indices, axis, s).unwrap(),
            );
        }
        let along_last = Tensor::from_vec_col_major(vec![3, 2, 1], vec![1_i64; 6]).unwrap();
        same(
            &Tensor::from_typed(tx.take_along_axis(&along_last, 2, s).unwrap()),
            &x.take_along_axis(&along_last, 2, s).unwrap(),
        );
    });
}

/// #2214: `dynamic_update_slice` has one spelling on the erased and typed
/// sugar, and both match the engine method.
#[test]
fn dynamic_update_slice_matches_the_session_form() {
    let data: Vec<f64> = (0..6).map(f64::from).collect();
    let x = t(&[3, 2], data.clone());
    let tx = TypedTensor::<f64>::from_vec_col_major(vec![3, 2], data).unwrap();
    let update = t(&[2, 1], vec![10.0, 20.0]);
    let typed_update =
        TypedTensor::<f64>::from_vec_col_major(vec![2, 1], vec![10.0, 20.0]).unwrap();
    in_session(|s| {
        for start in [[0_i64, 1], [2, 1], [-1, 0]] {
            let starts = Tensor::from_vec_col_major(vec![2], start.to_vec()).unwrap();
            let expected = s
                .dynamic_update_slice_read(
                    tenferro_tensor::TensorRead::from_tensor(&x),
                    tenferro_tensor::TensorRead::from_tensor(&update),
                    tenferro_tensor::TensorRead::from_tensor(&starts),
                )
                .unwrap();
            same(
                &x.dynamic_update_slice(&update, &starts, s).unwrap(),
                &expected,
            );
            same(
                &Tensor::from_typed(tx.dynamic_update_slice(&typed_update, &starts, s).unwrap()),
                &expected,
            );
        }
    });
}

/// The typed composites (activations, normalizations, masked softmax,
/// `where_select`) are the erased composites on a borrowed typed tensor.
#[test]
fn typed_composites_match_the_erased_form() {
    let data = vec![-1.5, -0.25, 0.0, 0.5, 1.25, 2.0];
    let x = t(&[2, 3], data.clone());
    let tx = TypedTensor::<f64>::from_vec_col_major(vec![2, 3], data).unwrap();
    let y = t(&[2, 3], vec![0.75; 6]);
    let ty = TypedTensor::<f64>::from_vec_col_major(vec![2, 3], vec![0.75; 6]).unwrap();
    let flags = vec![true, false, true, true, false, true];
    let mask = Tensor::from_vec_col_major(vec![2, 3], flags.clone()).unwrap();
    let tmask = TypedTensor::<bool>::from_vec_col_major(vec![2, 3], flags).unwrap();
    let weight = t(&[3], vec![1.0, 2.0, 0.5]);
    let tweight = TypedTensor::<f64>::from_vec_col_major(vec![3], vec![1.0, 2.0, 0.5]).unwrap();
    let bias = t(&[3], vec![0.0, -1.0, 1.0]);
    let tbias = TypedTensor::<f64>::from_vec_col_major(vec![3], vec![0.0, -1.0, 1.0]).unwrap();
    let typed = |out: TypedTensor<f64>| Tensor::from_typed(out);
    in_session(|s| {
        same(&typed(tx.rem(&ty, s).unwrap()), &x.rem(&y, s).unwrap());
        same(&typed(tx.erf(s).unwrap()), &x.erf(s).unwrap());
        same(&typed(tx.sigmoid(s).unwrap()), &x.sigmoid(s).unwrap());
        same(&typed(tx.silu(s).unwrap()), &x.silu(s).unwrap());
        same(&typed(tx.softplus(s).unwrap()), &x.softplus(s).unwrap());
        same(&typed(tx.gelu(s).unwrap()), &x.gelu(s).unwrap());
        same(&typed(tx.gelu_tanh(s).unwrap()), &x.gelu_tanh(s).unwrap());
        same(
            &typed(tx.reduce_mean(Some(&[1]), s).unwrap()),
            &x.reduce_mean(Some(&[1]), s).unwrap(),
        );
        same(
            &typed(tx.log_softmax(1, s).unwrap()),
            &x.log_softmax(1, s).unwrap(),
        );
        same(
            &typed(tx.masked_log_softmax(&tmask, 1, s).unwrap()),
            &x.masked_log_softmax(&mask, 1, s).unwrap(),
        );
        same(
            &typed(
                tx.layer_norm(1, Some(&tweight), Some(&tbias), 1e-5, s)
                    .unwrap(),
            ),
            &x.layer_norm(1, Some(&weight), Some(&bias), 1e-5, s)
                .unwrap(),
        );
        same(
            &typed(
                tx.rms_norm(1, Some(&tweight), Some(&tbias), 1e-5, s)
                    .unwrap(),
            ),
            &x.rms_norm(1, Some(&weight), Some(&bias), 1e-5, s).unwrap(),
        );
        same(
            &typed(tmask.where_select(&tx, &ty, s).unwrap()),
            &mask.where_select(&x, &y, s).unwrap(),
        );
    });
}

#[test]
fn dot_family_matches_the_session_form() {
    let config = DotGeneralConfig {
        lhs_contracting_dims: [1].as_slice().into(),
        rhs_contracting_dims: [0].as_slice().into(),
        lhs_batch_dims: [2].as_slice().into(),
        rhs_batch_dims: [2].as_slice().into(),
    };
    let lhs = t(&[2, 3, 2], (0..12).map(f64::from).collect());
    let rhs = t(&[3, 2, 2], (0..12).map(|v| f64::from(v) * 0.5).collect());
    let tl =
        TypedTensor::<f64>::from_vec_col_major(vec![2, 3, 2], (0..12).map(f64::from).collect())
            .unwrap();
    let tr = TypedTensor::<f64>::from_vec_col_major(
        vec![3, 2, 2],
        (0..12).map(|v| f64::from(v) * 0.5).collect(),
    )
    .unwrap();
    let cl = Tensor::from_vec_col_major(
        vec![1, 2],
        vec![Complex64::new(1.0, 2.0), Complex64::new(-1.0, 0.5)],
    )
    .unwrap();
    let cr = Tensor::from_vec_col_major(
        vec![2, 1],
        vec![Complex64::new(0.5, -1.0), Complex64::new(2.0, 1.0)],
    )
    .unwrap();
    let matrix = DotGeneralConfig {
        lhs_contracting_dims: [1].as_slice().into(),
        rhs_contracting_dims: [0].as_slice().into(),
        lhs_batch_dims: [].as_slice().into(),
        rhs_batch_dims: [].as_slice().into(),
    };
    in_session(|s| {
        let expected = s
            .dot_general_read(
                TensorRead::from_tensor(&lhs),
                TensorRead::from_tensor(&rhs),
                &config,
            )
            .unwrap();
        same(
            &lhs.dot_general(&rhs, config.clone(), s).unwrap(),
            &expected,
        );
        same(
            &Tensor::from_typed(tl.dot_general(&tr, config.clone(), s).unwrap()),
            &expected,
        );
        for (lc, rc) in [(false, false), (true, false), (false, true), (true, true)] {
            let receiver = cl
                .dot_general_with(
                    &cr,
                    matrix.clone(),
                    &tenferro_tensor::DotGeneralOptions::default()
                        .lhs(conj(lc))
                        .rhs(conj(rc)),
                    s,
                )
                .unwrap();
            let session = s
                .dot_general_with_conj_read(
                    tenferro_tensor::TensorRead::from_tensor(&cl),
                    tenferro_tensor::TensorRead::from_tensor(&cr),
                    &matrix,
                    lc,
                    rc,
                )
                .unwrap();
            assert_eq!(
                receiver.as_slice::<Complex64>().unwrap(),
                session.as_slice::<Complex64>().unwrap()
            );
            let typed_l = TypedTensor::<Complex64>::from_vec_col_major(
                vec![1, 2],
                cl.as_slice::<Complex64>().unwrap().to_vec(),
            )
            .unwrap();
            let typed_r = TypedTensor::<Complex64>::from_vec_col_major(
                vec![2, 1],
                cr.as_slice::<Complex64>().unwrap().to_vec(),
            )
            .unwrap();
            let typed = typed_l
                .dot_general_with(
                    &typed_r,
                    matrix.clone(),
                    &tenferro_tensor::DotGeneralOptions::default()
                        .lhs(conj(lc))
                        .rhs(conj(rc)),
                    s,
                )
                .unwrap();
            assert_eq!(
                typed.host_data().unwrap(),
                session.as_slice::<Complex64>().unwrap()
            );
        }
    });
}

#[test]
fn scaling_family_matches_multiplication_by_a_rank0_factor() {
    let x = t(&[3], vec![1.0, -2.0, 0.5]);
    let ints = Tensor::from_vec_col_major(vec![2], vec![3_i64, -4]).unwrap();
    let c = Tensor::from_vec_col_major(vec![1], vec![Complex64::new(1.0, 2.0)]).unwrap();
    let tx = TypedTensor::<f64>::from_vec_col_major(vec![3], vec![1.0, -2.0, 0.5]).unwrap();
    let tc = TypedTensor::<Complex64>::from_vec_col_major(vec![1], vec![Complex64::new(1.0, 2.0)])
        .unwrap();
    in_session(|s| {
        assert_eq!(
            x.scale_real(-2.0, s).unwrap().as_slice::<f64>().unwrap(),
            &[-2.0, 4.0, -1.0]
        );
        assert_eq!(
            tx.scale_real(-2.0, s).unwrap().host_data().unwrap(),
            &[-2.0, 4.0, -1.0]
        );
        // Integer factors round, as on the eager surface.
        assert_eq!(
            ints.scale_real(1.6, s).unwrap().as_slice::<i64>().unwrap(),
            &[6, -8]
        );
        assert!(ints.scale_real(f64::NAN, s).is_err());
        let i = Complex64::new(0.0, 1.0);
        assert_eq!(
            c.scale_complex(i, s)
                .unwrap()
                .as_slice::<Complex64>()
                .unwrap(),
            &[Complex64::new(-2.0, 1.0)]
        );
        assert_eq!(
            tc.scale_complex(i, s).unwrap().host_data().unwrap(),
            &[Complex64::new(-2.0, 1.0)]
        );
        assert!(x.scale_complex(i, s).is_err());
        assert!(tx.scale_complex(i, s).is_err());
    });
}

#[test]
fn scale_factors_follow_the_shared_dtype_rules() {
    use num_complex::Complex32;
    use tenferro_runtime::scale::{complex_scale_scalar, real_scale_scalar};
    use tenferro_tensor::DType;

    assert_eq!(
        real_scale_scalar(DType::F32, 0.5)
            .unwrap()
            .as_slice::<f32>()
            .unwrap(),
        &[0.5]
    );
    assert_eq!(
        real_scale_scalar(DType::I32, -2.5)
            .unwrap()
            .as_slice::<i32>()
            .unwrap(),
        &[-3]
    );
    assert_eq!(
        real_scale_scalar(DType::Bool, 0.0)
            .unwrap()
            .as_slice::<bool>()
            .unwrap(),
        &[false]
    );
    assert_eq!(
        real_scale_scalar(DType::C32, 2.0)
            .unwrap()
            .as_slice::<Complex32>()
            .unwrap(),
        &[Complex32::new(2.0, 0.0)]
    );
    assert_eq!(
        real_scale_scalar(DType::C64, 2.0)
            .unwrap()
            .as_slice::<Complex64>()
            .unwrap(),
        &[Complex64::new(2.0, 0.0)]
    );
    assert!(real_scale_scalar(DType::I32, 1e10).is_err());
    assert!(real_scale_scalar(DType::I64, 1e30).is_err());
    assert!(real_scale_scalar(DType::Bool, f64::INFINITY).is_err());
    assert_eq!(
        complex_scale_scalar(DType::C32, Complex64::new(1.0, -1.0))
            .unwrap()
            .as_slice::<Complex32>()
            .unwrap(),
        &[Complex32::new(1.0, -1.0)]
    );
    assert!(complex_scale_scalar(DType::I64, Complex64::new(1.0, 0.0)).is_err());
}

fn conj(yes: bool) -> tenferro_tensor::Conj {
    if yes {
        tenferro_tensor::Conj::Yes
    } else {
        tenferro_tensor::Conj::No
    }
}
