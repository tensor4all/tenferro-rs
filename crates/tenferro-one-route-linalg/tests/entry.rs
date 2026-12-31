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
    Cholesky, Eigh, Eigvalsh, FullPivLu, FullPivLuSolve, FullPivLuTruncated, HouseholderQr, Lu,
    MatOp, Qr, QrGauge, RankRevealingQr, Solve, Svd, SvdShape, Svdvals, TriangularSolve, Uplo,
    VectorGauge,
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
}
