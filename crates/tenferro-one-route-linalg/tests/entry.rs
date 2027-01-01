//! What every op here has in common: a destination of the caller gets the same
//! bits as a fresh output, and the threads of the engine change nothing.

mod common;

use common::{bits, dims, noise, random, single, stacked, tensor, values, Mat, Num, C};
use tenferro_core::{
    engine::Engine,
    layout::Layout,
    op::{apply_outputs, run_into, run_into_with_modes, Error, Op},
    target::{Coeff, TargetMode},
    tensor::{DType, Tensor},
};
use tenferro_cpu::one_route::{engine, serial, CpuEngineExt};
use tenferro_one_route_linalg::{
    Cholesky, Det, Eig, Eigh, Eigvals, Eigvalsh, FullPivLu, FullPivLuSolve, FullPivLuTruncated,
    HouseholderQr, Inv, Lstsq, Lu, MatOp, Norm, NormOrd, Outer, Pinv, Qr, QrGauge, RankRevealingQr,
    Slogdet, Solve, Svd, SvdShape, Svdvals, TriangularSolve, Uplo, VectorGauge,
};

/// Calls `$check(op, inputs)` for every op, in more than one variant where the
/// variant has a path of its own.
macro_rules! every_op {
    ($n:expr, $batch:expr, $t:ty, $check:expr) => {{
        let (n, batch) = ($n, $batch);
        let general: Vec<Mat> = (0..batch).map(|b| random::<$t>(b, n, n)).collect();
        // Hermitian and positive definite, and as a triangle well conditioned.
        let definite: Vec<Mat> = general
            .iter()
            .map(|a| {
                Mat::from_fn(n, n, |i, j| {
                    let shift = if i == j { 2.0 * n as f64 } else { 0.0 };
                    (a.at(i, j) + a.at(j, i).conj()) * 0.5 + shift
                })
            })
            .collect();
        let (a, h) = (&stacked::<$t>(&general), &stacked::<$t>(&definite));
        let b = &tensor::<$t>(
            &[n, 2, batch as usize],
            &noise::<$t>(7, n * 2 * batch as usize),
        );
        let positive = QrGauge::PositiveDiagonal;
        let canonical = VectorGauge::CanonicalPivot;
        $check(
            &Svd {
                gauge: canonical,
                ..Default::default()
            },
            &[a][..],
        );
        $check(
            &Svd {
                shape: SvdShape::Full,
                ..Default::default()
            },
            &[a],
        );
        $check(&Svdvals, &[a]);
        $check(
            &Eigh {
                gauge: canonical,
                uplo: Uplo::Upper,
            },
            &[h],
        );
        $check(&Eigvalsh::default(), &[h]);
        $check(&Eig, &[a]);
        $check(&Eigvals, &[a]);
        $check(&Qr { gauge: positive }, &[a]);
        $check(
            &RankRevealingQr {
                gauge: positive,
                ..Default::default()
            },
            &[a],
        );
        $check(&Lu, &[a]);
        $check(&FullPivLu, &[a]);
        $check(
            &FullPivLuTruncated {
                max_rank: Some(2),
                ..Default::default()
            },
            &[a],
        );
        $check(&Cholesky::default(), &[h]);
        $check(&Cholesky { uplo: Uplo::Upper }, &[h]);
        $check(&Solve::default(), &[a, b]);
        $check(&FullPivLuSolve::default(), &[a, b]);
        $check(
            &TriangularSolve {
                op: MatOp::Adjoint,
                ..Default::default()
            },
            &[h, b],
        );
        $check(&Det, &[a]);
        $check(&Slogdet, &[a]);
        $check(&Inv, &[a]);
        $check(&Pinv::default(), &[a]);
        $check(&Lstsq, &[a, b]);
        $check(&Norm::default().axes([0, 1]), &[a]);
        $check(&Norm::new(NormOrd::P(2.0)).axes([1, 0]), &[a]);
        $check(&Norm::new(NormOrd::Inf).axes([2, 0]), &[a]);
        $check(&Norm::new(NormOrd::P(3.0)).axes([-1]), &[a]);
        $check(&Norm::default().axes([]), &[a]);
    }};
}

/// A tensor like `x` that holds something else, with a gap after each column
/// if `padded`.
fn destination(x: &Tensor, padded: bool) -> Tensor {
    fn filled<T: tenferro_core::tensor::Element>(layout: Layout, value: T) -> Tensor {
        let buffer = hostbuf::Buffer::from(vec![value; layout.span().end]);
        let tensor = Tensor::from_host_buffer(layout, buffer);
        tensor.ok().unwrap().into_dyn()
    }
    let mut strides = Vec::new();
    let mut next = 1;
    for (axis, &dim) in dims(x).iter().enumerate() {
        strides.push(next);
        let gap = (padded && axis == 0) as usize;
        next *= (dim + gap) as isize;
    }
    let layout = Layout::new(dims(x), &strides, 0).unwrap();
    match x.dtype() {
        DType::F32 => filled(layout, f32::NAN),
        DType::F64 => filled(layout, f64::NAN),
        DType::C32 => filled(layout, num_complex::Complex32::new(f32::NAN, 0.0)),
        DType::C64 => filled(layout, C::new(f64::NAN, 0.0)),
        _ => filled(layout, -7_i64),
    }
}

fn destinations_of_the_caller<T: Num>() {
    fn check<O: Op + std::fmt::Debug>(op: &O, inputs: &[&Tensor]) {
        let mut engine = serial();
        let fresh = apply_outputs(op, &mut engine, inputs.iter().copied()).unwrap();
        for padded in [false, true] {
            let mut into: Vec<_> = fresh.iter().map(|y| destination(y, padded)).collect();
            run_into(op, &mut engine, inputs.iter().copied(), &mut into).unwrap();
            for (y, fresh) in into.iter().zip(&fresh) {
                assert_eq!(bits(y), bits(fresh), "{op:?} padded: {padded}");
            }
        }
    }
    every_op!(4, 3, T, check);
}

#[test]
fn a_destination_of_the_caller_gets_the_bits_of_a_fresh_output() {
    all_dtypes!(destinations_of_the_caller());
}

/// The contract gives these ops an overwrite only. One output with a combine
/// mode is enough to refuse the call, and then no output changes.
fn a_combine_writes_nothing<T: Num>() {
    fn check<O: Op + std::fmt::Debug>(op: &O, inputs: &[&Tensor]) {
        let mut engine = serial();
        let fresh = apply_outputs(op, &mut engine, inputs.iter().copied()).unwrap();
        let combine = |alpha, beta| TargetMode::Combine {
            alpha: Coeff::real(alpha),
            beta: Coeff::real(beta),
        };
        for padded in [false, true] {
            // The results themselves, which any of the updates would change.
            let mut into: Vec<_> = fresh.iter().map(|y| destination(y, padded)).collect();
            run_into(op, &mut engine, inputs.iter().copied(), &mut into).unwrap();
            let before: Vec<_> = into.iter().map(bits).collect();
            let used = engine.usage();
            for mode in [combine(2.0, 1.0), combine(2.0, 0.0), combine(1.0, 1.0)] {
                for output in 0..into.len() {
                    let mut modes = vec![TargetMode::Overwrite; into.len()];
                    modes[output] = mode;
                    let inputs = inputs.iter().copied();
                    let result = run_into_with_modes(op, &mut engine, inputs, &mut into, &modes);
                    let at = format!("{op:?} output {output} {mode:?} padded: {padded}");
                    assert!(
                        matches!(result, Err(Error::Unsupported)),
                        "{at}: {result:?}"
                    );
                    let after: Vec<_> = into.iter().map(bits).collect();
                    assert!(after == before, "{at}: a destination changed");
                }
            }
            // No kernel ran and nothing was staged.
            assert_eq!(engine.usage(), used, "{op:?}");
            let modes = vec![TargetMode::Overwrite; into.len()];
            let inputs = inputs.iter().copied();
            run_into_with_modes(op, &mut engine, inputs, &mut into, &modes).unwrap();
        }
    }
    every_op!(4, 3, T, check);
}

#[test]
fn a_combine_mode_is_refused_before_any_destination_changes() {
    all_dtypes!(a_combine_writes_nothing());
}

fn engine_of(threads: usize) -> Engine {
    engine(
        threadteam::Pool::builder()
            .threads(threads)
            .build()
            .unwrap(),
    )
}

#[test]
fn a_batch_gives_the_same_bits_with_one_two_and_four_threads() {
    let mut engines = [1, 2, 4].map(engine_of);
    assert_eq!(engines[2].threads(), 4);
    let mut check = |op: &dyn Fn(&mut Engine) -> Vec<Tensor>| {
        let expected: Vec<_> = op(&mut serial()).iter().map(bits).collect();
        for engine in &mut engines {
            let y: Vec<_> = op(engine).iter().map(bits).collect();
            assert!(y == expected);
        }
    };
    // Enough matrices that the provider gives every thread some of them.
    every_op!(8, 64, C, |op: &_, inputs: &[&Tensor]| {
        check(&|engine| apply_outputs(op, engine, inputs.iter().copied()).unwrap())
    });
    let items: Vec<Mat> = (0..64).map(|b| random::<C>(b, 8, 4)).collect();
    let (a, block) = (stacked::<C>(&items), stacked::<C>(&items));
    check(&|engine| {
        let qr = HouseholderQr::factor(engine, &a)
            .and_then(|qr| qr.append(engine, &block))
            .unwrap();
        let r = qr.r(engine, QrGauge::PositiveDiagonal).unwrap();
        let q = qr.q_columns(engine, 0..8, QrGauge::PositiveDiagonal);
        let product = qr.apply_q(engine, &r, QrGauge::PositiveDiagonal);
        vec![q.unwrap(), product.unwrap(), r]
    });
    // From factors, also when each matrix is tiny.
    for (m, n) in [(8, 4), (2, 2)] {
        let q: Vec<Mat> = (0..64).map(|b| random::<C>(b, m, n)).collect();
        let (q, r) = (stacked::<C>(&q), stacked::<C>(&vec![Mat::eye(n); 64]));
        check(&|engine| {
            let qr = HouseholderQr::from_factors(engine, &q, &r).unwrap();
            vec![qr.r(engine, QrGauge::Raw).unwrap()]
        });
    }
}

#[test]
fn one_larger_matrix_gives_the_same_factors_with_threads() {
    let a = single::<f64>(&random::<f64>(1, 96, 96));
    let mut threaded = engine_of(4);
    let near = |x: &Tensor, y: &Tensor| {
        let pairs = values(x).into_iter().zip(values(y));
        let error = pairs.map(|(x, y)| (x - y).norm()).fold(0.0, f64::max);
        assert!(error < 1e-9, "{error:e}");
    };
    let mut check = |op: &dyn Fn(&mut Engine) -> Vec<Tensor>| {
        let (x, y) = (op(&mut serial()), op(&mut threaded));
        x.iter().zip(&y).for_each(|(x, y)| near(x, y));
    };
    check(&|engine| apply_outputs(&Qr::default(), engine, [&a]).unwrap());
    check(&|engine| apply_outputs(&Lu, engine, [&a]).unwrap());
    check(&|engine| apply_outputs(&Svdvals, engine, [&a]).unwrap());
    check(&|engine| apply_outputs(&Slogdet, engine, [&a]).unwrap());
    check(&|engine| apply_outputs(&Inv, engine, [&a]).unwrap());
    check(&|engine| apply_outputs(&Pinv::default(), engine, [&a]).unwrap());
    check(&|engine| apply_outputs(&Lstsq, engine, [&a, &a]).unwrap());
    check(&|engine| apply_outputs(&Norm::default(), engine, [&a]).unwrap());
    let v = tensor::<f64>(&[300], &noise::<f64>(2, 300));
    check(&|engine| apply_outputs(&Outer, engine, [&v, &v]).unwrap());
}

#[test]
fn growing_kept_scratch_retries_on_insufficient_workspace_and_updates_usage() {
    use tcontract_exec::Exec;
    use tenferro_core::op::apply;

    let hpd = |n: usize| -> Tensor {
        let a = random::<f64>(n as u64 + 10, n, n);
        let mut prod = a.dot(&a.h());
        for i in 0..n {
            prod.v[i * (n + 1)] = common::c(prod.at(i, i).re + (n as f64), 0.0);
        }
        single::<f64>(&prod)
    };

    let mut engine = serial();
    let a2 = hpd(2);
    let a16 = hpd(16);
    let a24 = hpd(24);

    // Start with a small Cholesky call (leaves kept scratch much smaller than n=16 SVD needs).
    let l2 = apply(&Cholesky::default(), &mut engine, [&a2]).unwrap();
    let after_chol2 = engine.cache_usage().scratch_bytes;
    assert_eq!(engine.usage().scratch_bytes, after_chol2);
    assert_eq!(dims(&l2), [2, 2]);

    // SVD n=16 with canonical pivot gauge needs far more workspace than kept -> retries and grows.
    let svd_op = Svd {
        gauge: VectorGauge::CanonicalPivot,
        ..Default::default()
    };
    let svd_needed = tlinalg::svd::svd_workspace::<f64>(16, 16, false, 1, &Exec::serial()).unwrap();
    assert!(after_chol2 < svd_needed);
    let mut svd_out = apply_outputs(&svd_op, &mut engine, [&a16]).unwrap();
    let after_svd16 = engine.cache_usage().scratch_bytes;
    assert!(after_svd16 >= svd_needed);
    assert_eq!(engine.usage().scratch_bytes, after_svd16);

    // `run_into` on the warmed engine uses the kept scratch directly and matches fresh bits.
    let svd_ref: Vec<_> = svd_out.iter().map(bits).collect();
    run_into(&svd_op, &mut engine, [&a16], &mut svd_out).unwrap();
    assert_eq!(svd_out.iter().map(bits).collect::<Vec<_>>(), svd_ref);

    // Clearing caches drops kept scratch back to 0; Cholesky Upper and Eigh Upper retry cleanly.
    engine.clear_caches();
    assert_eq!(engine.cache_usage().scratch_bytes, 0);
    let upper_op = Cholesky { uplo: Uplo::Upper };
    let mut u24 = apply_outputs(&upper_op, &mut engine, [&a24]).unwrap();
    assert!(engine.cache_usage().scratch_bytes > 0);
    assert!(engine.usage().scratch_bytes >= engine.cache_usage().scratch_bytes);
    let u24_ref = bits(&u24[0]);
    run_into(&upper_op, &mut engine, [&a24], &mut u24).unwrap();
    assert_eq!(bits(&u24[0]), u24_ref);

    engine.clear_caches();
    let eigh_op = Eigh {
        uplo: Uplo::Upper,
        gauge: VectorGauge::CanonicalPivot,
    };
    let mut eigh_out = apply_outputs(&eigh_op, &mut engine, [&a16]).unwrap();
    let eigh_ref: Vec<_> = eigh_out.iter().map(bits).collect();
    run_into(&eigh_op, &mut engine, [&a16], &mut eigh_out).unwrap();
    assert_eq!(eigh_out.iter().map(bits).collect::<Vec<_>>(), eigh_ref);
}

#[test]
fn in_place_operand_matches_copied_operand_across_ops_and_run_into() {
    use common::{c, strided};

    fn check_dtype<T: Num>() {
        let n = 4;
        let batch = 2;
        let general: Vec<Mat> = (0..batch).map(|b| random::<T>(b + 100, n, n)).collect();
        let definite: Vec<Mat> = general
            .iter()
            .map(|a| {
                Mat::from_fn(n, n, |i, j| {
                    let shift = if i == j { 2.0 * n as f64 } else { 0.0 };
                    (a.at(i, j) + a.at(j, i).conj()) * 0.5 + shift
                })
            })
            .collect();
        let all_a: Vec<C> = general.iter().flat_map(|m| m.v.iter().copied()).collect();
        let all_h: Vec<C> = definite.iter().flat_map(|m| m.v.iter().copied()).collect();
        let all_b = noise::<T>(77, n * 2 * batch as usize);

        let reversed_of = |dims: &[usize], vals: &[C]| -> Tensor {
            let compact = Layout::compact(dims).unwrap();
            let rev_strides: Vec<isize> = compact.strides().iter().map(|s| -s).collect();
            let start = dims.iter().product::<usize>().saturating_sub(1) as isize;
            let layout = Layout::new(dims, &rev_strides, start).unwrap();
            strided::<T>(layout, vals)
        };
        let padded_of = |dims: &[usize], vals: &[C]| -> Tensor {
            let gap = (dims[0] + 2) as isize;
            let strides = vec![1, gap, gap * dims[1] as isize];
            let layout = Layout::new(dims, &strides, 3).unwrap();
            strided::<T>(layout, vals)
        };

        let shape_mat = [n, n, batch as usize];
        let shape_rhs = [n, 2, batch as usize];
        let a_compact = tensor::<T>(&shape_mat, &all_a);
        let a_padded = padded_of(&shape_mat, &all_a);
        let a_reversed = reversed_of(&shape_mat, &all_a);
        let h_compact = tensor::<T>(&shape_mat, &all_h);
        let h_padded = padded_of(&shape_mat, &all_h);
        let h_reversed = reversed_of(&shape_mat, &all_h);
        let b_compact = tensor::<T>(&shape_rhs, &all_b);
        let b_padded = padded_of(&shape_rhs, &all_b);
        let b_reversed = reversed_of(&shape_rhs, &all_b);

        let compare = |op: &dyn Fn(&mut Engine, bool) -> Vec<Tensor>,
                       in_place_fn: &dyn Fn(&mut Engine) -> Vec<Tensor>,
                       expect_in_place_zero_packed: bool| {
            let mut e_in = serial();
            let y_in = in_place_fn(&mut e_in);
            if expect_in_place_zero_packed {
                assert_eq!(e_in.usage().packed, 0);
            }
            let mut e_cp = serial();
            let y_cp = op(&mut e_cp, true);
            assert!(e_cp.usage().packed > 0);
            for (a, b) in y_in.iter().zip(&y_cp) {
                assert_eq!(bits(a), bits(b));
            }
            // Also verify `run_into` via the same in-place path matches copied output.
            let mut e_pad = serial();
            let y_pad = op(&mut e_pad, false);
            for (a, b) in y_pad.iter().zip(&y_cp) {
                assert_eq!(bits(a), bits(b));
            }
        };

        macro_rules! check_unary {
            ($op:expr, $compact:expr, $padded:expr, $reversed:expr, $zero_packed:expr) => {{
                let op = $op;
                compare(
                    &|e, rev| {
                        let x = if rev { &$reversed } else { &$padded };
                        apply_outputs(&op, e, [x]).unwrap()
                    },
                    &|e| {
                        let mut out = apply_outputs(&op, e, [&$compact]).unwrap();
                        run_into(&op, e, [&$compact], &mut out).unwrap();
                        out
                    },
                    $zero_packed,
                );
            }};
        }

        check_unary!(Svd::default(), a_compact, a_padded, a_reversed, true);
        check_unary!(
            Svd {
                gauge: VectorGauge::CanonicalPivot,
                ..Default::default()
            },
            a_compact,
            a_padded,
            a_reversed,
            true
        );
        check_unary!(
            Svd {
                shape: SvdShape::Full,
                ..Default::default()
            },
            a_compact,
            a_padded,
            a_reversed,
            true
        );
        check_unary!(Svdvals, a_compact, a_padded, a_reversed, true);
        check_unary!(Eigh::default(), h_compact, h_padded, h_reversed, true);
        check_unary!(
            Eigh {
                uplo: Uplo::Upper,
                gauge: VectorGauge::CanonicalPivot,
            },
            h_compact,
            h_padded,
            h_reversed,
            !T::COMPLEX
        );
        check_unary!(Eigvalsh::default(), h_compact, h_padded, h_reversed, true);
        check_unary!(
            Eigvalsh { uplo: Uplo::Upper },
            h_compact,
            h_padded,
            h_reversed,
            !T::COMPLEX
        );
        check_unary!(Cholesky::default(), h_compact, h_padded, h_reversed, true);
        check_unary!(
            Cholesky { uplo: Uplo::Upper },
            h_compact,
            h_padded,
            h_reversed,
            true
        );
        check_unary!(
            Qr {
                gauge: QrGauge::PositiveDiagonal
            },
            a_compact,
            a_padded,
            a_reversed,
            true
        );
        check_unary!(
            RankRevealingQr {
                gauge: QrGauge::PositiveDiagonal,
                ..Default::default()
            },
            a_compact,
            a_padded,
            a_reversed,
            true
        );
        check_unary!(Lu, a_compact, a_padded, a_reversed, true);
        check_unary!(Eig, a_compact, a_padded, a_reversed, true);
        check_unary!(Eigvals, a_compact, a_padded, a_reversed, true);
        check_unary!(Det, a_compact, a_padded, a_reversed, true);
        check_unary!(Slogdet, a_compact, a_padded, a_reversed, true);
        check_unary!(Inv, a_compact, a_padded, a_reversed, true);
        check_unary!(Pinv::default(), a_compact, a_padded, a_reversed, true);
        check_unary!(
            Norm::new(NormOrd::P(-2.0)).axes([0, 1]),
            a_compact,
            a_padded,
            a_reversed,
            true
        );
        check_unary!(FullPivLu, a_compact, a_padded, a_reversed, true);
        check_unary!(
            FullPivLuTruncated {
                max_rank: Some(2),
                ..Default::default()
            },
            a_compact,
            a_padded,
            a_reversed,
            true
        );

        // Binary ops: Lstsq, Solve, FullPivLuSolve, TriangularSolve.
        compare(
            &|e, rev| {
                let (a, b) = if rev {
                    (&a_reversed, &b_reversed)
                } else {
                    (&a_padded, &b_padded)
                };
                apply_outputs(&Lstsq, e, [a, b]).unwrap()
            },
            &|e| apply_outputs(&Lstsq, e, [&a_compact, &b_compact]).unwrap(),
            true,
        );
        for op in [Solve { transpose: false }, Solve { transpose: true }] {
            compare(
                &|e, rev| {
                    let (a, b) = if rev {
                        (&a_reversed, &b_reversed)
                    } else {
                        (&a_padded, &b_padded)
                    };
                    apply_outputs(&op, e, [a, b]).unwrap()
                },
                &|e| {
                    let mut out = apply_outputs(&op, e, [&a_compact, &b_compact]).unwrap();
                    run_into(&op, e, [&a_compact, &b_compact], &mut out).unwrap();
                    out
                },
                true,
            );
        }
        compare(
            &|e, rev| {
                let (a, b) = if rev {
                    (&a_reversed, &b_reversed)
                } else {
                    (&a_padded, &b_padded)
                };
                apply_outputs(&FullPivLuSolve::default(), e, [a, b]).unwrap()
            },
            &|e| {
                let mut out =
                    apply_outputs(&FullPivLuSolve::default(), e, [&a_compact, &b_compact]).unwrap();
                run_into(
                    &FullPivLuSolve::default(),
                    e,
                    [&a_compact, &b_compact],
                    &mut out,
                )
                .unwrap();
                out
            },
            true,
        );
        for mat_op in [MatOp::None, MatOp::Transpose, MatOp::Adjoint] {
            let tri = TriangularSolve {
                op: mat_op,
                ..Default::default()
            };
            compare(
                &|e, rev| {
                    let (a, b) = if rev {
                        (&h_reversed, &b_reversed)
                    } else {
                        (&h_padded, &b_padded)
                    };
                    apply_outputs(&tri, e, [a, b]).unwrap()
                },
                &|e| {
                    let mut out = apply_outputs(&tri, e, [&h_compact, &b_compact]).unwrap();
                    run_into(&tri, e, [&h_compact, &b_compact], &mut out).unwrap();
                    out
                },
                !(T::COMPLEX && mat_op == MatOp::Adjoint),
            );
        }
        let _ = c(0.0, 0.0);
    }

    all_dtypes!(check_dtype());

    // Spilled rank (> 8) with `Uplo::Upper` exercises the heap metadata path in `with_hermitian_raw`.
    let mut engine = serial();
    let h2 = Tensor::new([2, 2], &[4.0_f64, 1.0, 1.0, 3.0]).unwrap();
    let h9 = Tensor::new([2, 2, 1, 1, 1, 1, 1, 1, 1], &[4.0_f64, 1.0, 1.0, 3.0]).unwrap();
    let op = Eigh {
        uplo: Uplo::Upper,
        gauge: VectorGauge::CanonicalPivot,
    };
    let out2 = apply_outputs(&op, &mut engine, [&h2]).unwrap();
    let out9 = apply_outputs(&op, &mut engine, [&h9]).unwrap();
    assert_eq!(bits(&out9[0]), bits(&out2[0]));
    assert_eq!(bits(&out9[1]), bits(&out2[1]));
}
