//! The L1 table does the request envelope once per engine and shape, and its
//! results are bitwise those of the general path (tenferro-rs#2769).

use super::DotL1Stats;
use crate::CpuEngine;
use num_complex::Complex64;
use tenferro_tensor::{
    ContractionScalar, DotGeneralAccumulation, DotGeneralConfig, Tensor, TensorDot, TensorRead,
    TensorView, TensorWrite,
};

fn matmul_config() -> DotGeneralConfig {
    DotGeneralConfig {
        lhs_contracting_dims: [1].as_slice().into(),
        rhs_contracting_dims: [0].as_slice().into(),
        lhs_batch_dims: [].as_slice().into(),
        rhs_batch_dims: [].as_slice().into(),
    }
}

fn f64_data(len: usize, seed: f64) -> Vec<f64> {
    (0..len)
        .map(|i| ((i as f64 + seed) * 0.37).sin() + 0.1 * seed)
        .collect()
}

fn c64_data(len: usize, seed: f64) -> Vec<Complex64> {
    (0..len)
        .map(|i| {
            Complex64::new(
                ((i as f64 + seed) * 0.21).cos(),
                ((i as f64) * 0.13 - seed).sin(),
            )
        })
        .collect()
}

fn overwrite_f64() -> DotGeneralAccumulation {
    DotGeneralAccumulation::overwrite(tenferro_tensor::DType::F64).unwrap()
}

/// A request through the general path: a view operand is never specialised.
fn general_into(
    engine: &mut CpuEngine,
    lhs: &Tensor,
    rhs: &Tensor,
    accumulation: DotGeneralAccumulation,
    out: &mut Tensor,
) {
    let view = match lhs.dtype() {
        tenferro_tensor::DType::F64 => TensorView::F64(lhs.as_typed::<f64>().unwrap().as_view()),
        _ => TensorView::C64(lhs.as_typed::<Complex64>().unwrap().as_view()),
    };
    engine
        .dot_general_read_into_accum(
            TensorRead::from_view(view),
            TensorRead::from_tensor(rhs),
            &matmul_config(),
            accumulation,
            TensorWrite::from_tensor(out),
        )
        .unwrap();
}

fn bits_f64(tensor: &Tensor) -> Vec<u64> {
    tensor
        .as_slice::<f64>()
        .unwrap()
        .iter()
        .map(|v| v.to_bits())
        .collect()
}

fn bits_c64(tensor: &Tensor) -> Vec<(u64, u64)> {
    tensor
        .as_slice::<Complex64>()
        .unwrap()
        .iter()
        .map(|v| (v.re.to_bits(), v.im.to_bits()))
        .collect()
}

#[test]
fn envelope_work_happens_once_per_engine_and_shape_not_per_call() {
    let shapes = [(2, 2, 2), (4, 4, 4), (3, 5, 2)];
    let calls_per_shape = 40_u64;
    let mut engine = CpuEngine::serial();
    let config = matmul_config();
    for &(m, k, n) in &shapes {
        let a = Tensor::from_vec_col_major(vec![m, k], f64_data(m * k, 1.0)).unwrap();
        let b = Tensor::from_vec_col_major(vec![k, n], f64_data(k * n, 2.0)).unwrap();
        let mut out = Tensor::from_vec_col_major(vec![m, n], vec![0.0_f64; m * n]).unwrap();
        for _ in 0..calls_per_shape {
            engine
                .dot_general_read_into(
                    TensorRead::from_tensor(&a),
                    TensorRead::from_tensor(&b),
                    &config,
                    TensorWrite::from_tensor(&mut out),
                )
                .unwrap();
        }
    }
    let shape_count = shapes.len() as u64;
    assert_eq!(
        engine.dot_l1.stats(),
        DotL1Stats {
            hits: shape_count * (calls_per_shape - 1),
            fills: shape_count,
        },
        "validation, slot hashing and the shared-cache lookup run once per shape"
    );
    // The shared cache saw exactly one lookup per shape (a miss) plus the L1
    // hits, which are reported as hits: the statistics are what they were.
    let stats = engine.plan_cache().contraction_stats();
    assert_eq!(stats.misses, shape_count);
    assert_eq!(stats.hits, shape_count * (calls_per_shape - 1));
    assert_eq!(stats.entries as u64, shape_count);
}

#[test]
fn rank2_results_are_bitwise_those_of_the_general_path() {
    let mut fast = CpuEngine::serial();
    let mut general = CpuEngine::serial();
    for &(m, k, n) in &[(1, 1, 1), (2, 3, 2), (4, 4, 4), (8, 8, 8), (17, 9, 13)] {
        let a = Tensor::from_vec_col_major(vec![m, k], f64_data(m * k, 3.0)).unwrap();
        let b = Tensor::from_vec_col_major(vec![k, n], f64_data(k * n, 4.0)).unwrap();
        let seed = f64_data(m * n, 5.0);
        for accumulation in [
            overwrite_f64(),
            DotGeneralAccumulation {
                alpha: ContractionScalar::F64(0.5),
                beta: ContractionScalar::F64(-2.0),
                ..overwrite_f64()
            },
        ] {
            for _ in 0..3 {
                let mut got = Tensor::from_vec_col_major(vec![m, n], seed.clone()).unwrap();
                let mut want = Tensor::from_vec_col_major(vec![m, n], seed.clone()).unwrap();
                fast.dot_general_read_into_accum(
                    TensorRead::from_tensor(&a),
                    TensorRead::from_tensor(&b),
                    &matmul_config(),
                    accumulation,
                    TensorWrite::from_tensor(&mut got),
                )
                .unwrap();
                general_into(&mut general, &a, &b, accumulation, &mut want);
                assert_eq!(bits_f64(&got), bits_f64(&want), "f64 {m}x{k}x{n}");
            }
        }
    }
    assert!(fast.dot_l1.stats().hits > 0);
    assert_eq!(general.dot_l1.stats(), DotL1Stats::default());

    for &(m, k, n) in &[(2, 2, 2), (3, 4, 5), (8, 8, 8)] {
        let a = Tensor::from_vec_col_major(vec![m, k], c64_data(m * k, 1.0)).unwrap();
        let b = Tensor::from_vec_col_major(vec![k, n], c64_data(k * n, 2.0)).unwrap();
        for (lhs_conj, rhs_conj) in [(false, false), (true, false), (false, true)] {
            let accumulation = DotGeneralAccumulation {
                lhs_conj,
                rhs_conj,
                ..DotGeneralAccumulation::overwrite(tenferro_tensor::DType::C64).unwrap()
            };
            for _ in 0..3 {
                let zeros = vec![Complex64::new(0.0, 0.0); m * n];
                let mut got = Tensor::from_vec_col_major(vec![m, n], zeros.clone()).unwrap();
                let mut want = Tensor::from_vec_col_major(vec![m, n], zeros).unwrap();
                fast.dot_general_read_into_accum(
                    TensorRead::from_tensor(&a),
                    TensorRead::from_tensor(&b),
                    &matmul_config(),
                    accumulation,
                    TensorWrite::from_tensor(&mut got),
                )
                .unwrap();
                general_into(&mut general, &a, &b, accumulation, &mut want);
                assert_eq!(bits_c64(&got), bits_c64(&want), "c64 {m}x{k}x{n}");
            }
        }
    }
}

#[test]
fn clearing_or_rebounding_the_plan_cache_invalidates_every_engine_slot() {
    let plans = crate::CpuPlanCache::new();
    let mut first = CpuEngine::serial().with_plan_cache(plans.clone());
    let mut second = CpuEngine::serial().with_plan_cache(plans.clone());
    let a = Tensor::from_vec_col_major(vec![3, 3], f64_data(9, 1.0)).unwrap();
    let b = Tensor::from_vec_col_major(vec![3, 3], f64_data(9, 2.0)).unwrap();
    let mut out = Tensor::from_vec_col_major(vec![3, 3], vec![0.0_f64; 9]).unwrap();
    let mut run = |engine: &mut CpuEngine| {
        engine
            .dot_general_read_into(
                TensorRead::from_tensor(&a),
                TensorRead::from_tensor(&b),
                &matmul_config(),
                TensorWrite::from_tensor(&mut out),
            )
            .unwrap();
    };
    run(&mut first);
    run(&mut first);
    run(&mut second);
    run(&mut second);
    assert_eq!(first.dot_l1.stats(), DotL1Stats { hits: 1, fills: 1 });
    assert_eq!(second.dot_l1.stats(), DotL1Stats { hits: 1, fills: 1 });

    plans.clear();
    run(&mut first);
    run(&mut first);
    run(&mut second);
    run(&mut second);
    assert_eq!(
        first.dot_l1.stats(),
        DotL1Stats { hits: 2, fills: 2 },
        "a cleared cache refills both engines' slots"
    );
    assert_eq!(second.dot_l1.stats(), DotL1Stats { hits: 2, fills: 2 });

    plans.set_contraction_capacity(0);
    let before = (first.dot_l1.stats(), second.dot_l1.stats());
    run(&mut first);
    run(&mut first);
    run(&mut second);
    run(&mut second);
    assert_eq!(
        first.dot_l1.stats(),
        DotL1Stats {
            hits: before.0.hits,
            fills: before.0.fills + 2,
        },
        "with no retained slot nothing is remembered"
    );
    assert_eq!(
        second.dot_l1.stats(),
        DotL1Stats {
            hits: before.1.hits,
            fills: before.1.fills + 2,
        }
    );
    assert_eq!(plans.contraction_stats().entries, 0);

    plans.set_contraction_capacity(16);
    let before = (first.dot_l1.stats(), second.dot_l1.stats());
    run(&mut first);
    run(&mut second);
    run(&mut first);
    run(&mut second);
    assert_eq!(
        first.dot_l1.stats(),
        DotL1Stats {
            hits: before.0.hits + 1,
            fills: before.0.fills + 1,
        },
        "restoring a retained slot refills once and then hits again"
    );
    assert_eq!(
        second.dot_l1.stats(),
        DotL1Stats {
            hits: before.1.hits + 1,
            fills: before.1.fills + 1,
        }
    );

    plans.set_contraction_limit_bytes(0);
    let before = (first.dot_l1.stats(), second.dot_l1.stats());
    run(&mut first);
    run(&mut first);
    run(&mut second);
    run(&mut second);
    assert_eq!(
        first.dot_l1.stats(),
        DotL1Stats {
            hits: before.0.hits,
            fills: before.0.fills + 2,
        },
        "a byte bound of zero invalidates every slot and retains nothing"
    );
    assert_eq!(
        second.dot_l1.stats(),
        DotL1Stats {
            hits: before.1.hits,
            fills: before.1.fills + 2,
        }
    );
    assert_eq!(plans.contraction_stats().entries, 0);
}

#[test]
fn plans_over_the_byte_limit_are_not_remembered_and_match_the_general_path() {
    for limit in [0, 1] {
        let mut fast = CpuEngine::serial();
        let mut general = CpuEngine::serial();
        fast.plan_cache().set_contraction_limit_bytes(limit);
        general.plan_cache().set_contraction_limit_bytes(limit);
        let (m, k, n) = (4, 4, 4);
        let a = Tensor::from_vec_col_major(vec![m, k], f64_data(m * k, 1.0)).unwrap();
        let b = Tensor::from_vec_col_major(vec![k, n], f64_data(k * n, 2.0)).unwrap();
        let mut out = Tensor::from_vec_col_major(vec![m, n], vec![0.0_f64; m * n]).unwrap();
        let calls = 5_u64;
        for _ in 0..calls {
            fast.dot_general_read_into(
                TensorRead::from_tensor(&a),
                TensorRead::from_tensor(&b),
                &matmul_config(),
                TensorWrite::from_tensor(&mut out),
            )
            .unwrap();
            general_into(&mut general, &a, &b, overwrite_f64(), &mut out);
        }
        assert_eq!(
            fast.dot_l1.stats(),
            DotL1Stats {
                hits: 0,
                fills: calls,
            },
            "limit {limit}: an oversized plan is never remembered"
        );
        let fast_stats = fast.plan_cache().contraction_stats();
        let general_stats = general.plan_cache().contraction_stats();
        assert_eq!(fast_stats, general_stats, "limit {limit}");
        assert_eq!(fast_stats.hits, 0);
        assert_eq!(fast_stats.misses, calls);
        assert_eq!(fast_stats.entries, 0);
    }
}

#[test]
fn requests_the_table_does_not_specialise_run_the_general_path() {
    let mut engine = CpuEngine::serial();
    // A shape error is still the general path's error.
    let a = Tensor::from_vec_col_major(vec![2, 3], vec![1.0_f64; 6]).unwrap();
    let b = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64; 4]).unwrap();
    let mut out = Tensor::from_vec_col_major(vec![2, 2], vec![0.0_f64; 4]).unwrap();
    assert!(engine
        .dot_general_read_into(
            TensorRead::from_tensor(&a),
            TensorRead::from_tensor(&b),
            &matmul_config(),
            TensorWrite::from_tensor(&mut out),
        )
        .is_err());
    assert_eq!(engine.dot_l1.stats(), DotL1Stats::default());
}

#[test]
fn direct_gemm_replay_is_bitwise_the_plan_replay() {
    // Sizes below, at and above the fixed-size kernels, square and not: the
    // direct call is only taken where the plan is one serial faer GEMM, and
    // wherever it is taken it must equal the plan (a view operand keeps the
    // general path, which never uses the table).
    let mut fast = CpuEngine::serial();
    let mut general = CpuEngine::serial();
    let sizes = [
        (1, 1, 1),
        (2, 2, 2),
        (3, 3, 3),
        (4, 4, 4),
        (5, 5, 5),
        (6, 6, 6),
        (8, 8, 8),
        (16, 16, 16),
        (7, 9, 5),
        (33, 17, 29),
        (64, 64, 64),
    ];
    for &(m, k, n) in &sizes {
        let a = Tensor::from_vec_col_major(vec![m, k], f64_data(m * k, 3.0)).unwrap();
        let b = Tensor::from_vec_col_major(vec![k, n], f64_data(k * n, 4.0)).unwrap();
        for alpha in [1.0, 0.5, -1.25] {
            let accumulation = DotGeneralAccumulation {
                alpha: ContractionScalar::F64(alpha),
                ..overwrite_f64()
            };
            for _ in 0..3 {
                // NaN-filled output: an overwrite must never read it.
                let mut got =
                    Tensor::from_vec_col_major(vec![m, n], vec![f64::NAN; m * n]).unwrap();
                let mut want =
                    Tensor::from_vec_col_major(vec![m, n], vec![f64::NAN; m * n]).unwrap();
                fast.dot_general_read_into_accum(
                    TensorRead::from_tensor(&a),
                    TensorRead::from_tensor(&b),
                    &matmul_config(),
                    accumulation,
                    TensorWrite::from_tensor(&mut got),
                )
                .unwrap();
                general_into(&mut general, &a, &b, accumulation, &mut want);
                assert_eq!(
                    bits_f64(&got),
                    bits_f64(&want),
                    "f64 {m}x{k}x{n} alpha {alpha}"
                );
            }
        }
    }
    for &(m, k, n) in &[
        (2, 2, 2),
        (3, 3, 3),
        (4, 4, 4),
        (6, 6, 6),
        (8, 8, 8),
        (5, 7, 11),
        (32, 32, 32),
    ] {
        let a = Tensor::from_vec_col_major(vec![m, k], c64_data(m * k, 1.0)).unwrap();
        let b = Tensor::from_vec_col_major(vec![k, n], c64_data(k * n, 2.0)).unwrap();
        for (lhs_conj, rhs_conj) in [(false, false), (true, false), (false, true), (true, true)] {
            let accumulation = DotGeneralAccumulation {
                lhs_conj,
                rhs_conj,
                alpha: ContractionScalar::C64(Complex64::new(0.5, -0.25)),
                ..DotGeneralAccumulation::overwrite(tenferro_tensor::DType::C64).unwrap()
            };
            for _ in 0..3 {
                let nan = vec![Complex64::new(f64::NAN, f64::NAN); m * n];
                let mut got = Tensor::from_vec_col_major(vec![m, n], nan.clone()).unwrap();
                let mut want = Tensor::from_vec_col_major(vec![m, n], nan).unwrap();
                fast.dot_general_read_into_accum(
                    TensorRead::from_tensor(&a),
                    TensorRead::from_tensor(&b),
                    &matmul_config(),
                    accumulation,
                    TensorWrite::from_tensor(&mut got),
                )
                .unwrap();
                general_into(&mut general, &a, &b, accumulation, &mut want);
                assert_eq!(
                    bits_c64(&got),
                    bits_c64(&want),
                    "c64 {m}x{k}x{n} conj {lhs_conj}{rhs_conj}"
                );
            }
        }
    }
    assert!(
        fast.dot_l1.direct_runs() > 0,
        "the direct GEMM path must be exercised"
    );
}

#[test]
fn single_precision_hits_are_bitwise_the_general_path() {
    use num_complex::Complex32;
    use tenferro_tensor::DType;
    let mut fast = CpuEngine::serial();
    let mut general = CpuEngine::serial();
    for &n in &[2_usize, 4, 7, 16] {
        let len = n * n;
        let a32 = Tensor::from_vec_col_major(
            vec![n, n],
            f64_data(len, 1.0).into_iter().map(|x| x as f32).collect(),
        )
        .unwrap();
        let b32 = Tensor::from_vec_col_major(
            vec![n, n],
            f64_data(len, 2.0).into_iter().map(|x| x as f32).collect(),
        )
        .unwrap();
        let c = |v: Vec<Complex64>| -> Vec<Complex32> {
            v.into_iter()
                .map(|z| Complex32::new(z.re as f32, z.im as f32))
                .collect()
        };
        let a_c = Tensor::from_vec_col_major(vec![n, n], c(c64_data(len, 1.0))).unwrap();
        let b_c = Tensor::from_vec_col_major(vec![n, n], c(c64_data(len, 2.0))).unwrap();
        for (a, b) in [(&a32, &b32), (&a_c, &b_c)] {
            let dtype = a.dtype();
            let acc = || DotGeneralAccumulation::overwrite(dtype).unwrap();
            let zeros = |n: usize| {
                match dtype {
                    DType::F32 => Tensor::from_vec_col_major(vec![n, n], vec![0.0_f32; n * n]),
                    _ => Tensor::from_vec_col_major(
                        vec![n, n],
                        vec![Complex32::new(0.0, 0.0); n * n],
                    ),
                }
                .unwrap()
            };
            let mut expected = zeros(n);
            let view = match dtype {
                DType::F32 => TensorView::F32(a.as_typed::<f32>().unwrap().as_view()),
                _ => TensorView::C32(a.as_typed::<Complex32>().unwrap().as_view()),
            };
            general
                .dot_general_read_into_accum(
                    TensorRead::from_view(view),
                    TensorRead::from_tensor(b),
                    &matmul_config(),
                    acc(),
                    TensorWrite::from_tensor(&mut expected),
                )
                .unwrap();
            let before = fast.dot_l1.stats();
            for call in 0..3 {
                let mut out = zeros(n);
                fast.dot_general_read_into_accum(
                    TensorRead::from_tensor(a),
                    TensorRead::from_tensor(b),
                    &matmul_config(),
                    acc(),
                    TensorWrite::from_tensor(&mut out),
                )
                .unwrap();
                match dtype {
                    DType::F32 => assert_eq!(
                        out.as_slice::<f32>().unwrap(),
                        expected.as_slice::<f32>().unwrap(),
                        "n {n} call {call}"
                    ),
                    _ => assert_eq!(
                        out.as_slice::<Complex32>().unwrap(),
                        expected.as_slice::<Complex32>().unwrap(),
                        "n {n} call {call}"
                    ),
                }
            }
            let after = fast.dot_l1.stats();
            assert_eq!(after.fills - before.fills, 1);
            assert_eq!(after.hits - before.hits, 2);
        }
    }
}
