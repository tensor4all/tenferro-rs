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

#[cfg(any(feature = "dtype-c64", feature = "dtype-f32"))]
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
        #[cfg(feature = "dtype-f32")]
        tenferro_tensor::DType::F32 => TensorView::F32(lhs.as_typed::<f32>().unwrap().as_view()),
        #[cfg(feature = "dtype-c32")]
        tenferro_tensor::DType::C32 => {
            TensorView::C32(lhs.as_typed::<num_complex::Complex32>().unwrap().as_view())
        }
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

#[cfg(feature = "dtype-c64")]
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

    #[cfg(feature = "dtype-c64")]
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
    #[cfg(feature = "dtype-c64")]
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

#[cfg(feature = "dtype-f32")]
#[test]
fn single_precision_direct_faer_matches_plan_bits() {
    // Neither shape can use the 2..=5 square kernel, so a direct hit must be Faer.
    for (m, k, n) in [(7, 9, 5), (16, 16, 16)] {
        let replay = |a: &Tensor, b: &Tensor, acc, nan_output: &dyn Fn() -> Tensor| {
            let mut fast = CpuEngine::serial();
            let mut want = nan_output();
            general_into(&mut CpuEngine::serial(), a, b, acc, &mut want);
            let mut run = || {
                let mut out = nan_output();
                fast.dot_general_read_into_accum(
                    TensorRead::from_tensor(a),
                    TensorRead::from_tensor(b),
                    &matmul_config(),
                    acc,
                    TensorWrite::from_tensor(&mut out),
                )
                .unwrap();
                out
            };
            let _fill = run();
            let got = run();
            assert_eq!(fast.dot_l1.direct_runs(), 1);
            (got, want)
        };

        let real = |len, seed| f64_data(len, seed).into_iter().map(|x| x as f32).collect();
        let a = Tensor::from_vec_col_major(vec![m, k], real(m * k, 1.0)).unwrap();
        let b = Tensor::from_vec_col_major(vec![k, n], real(k * n, 2.0)).unwrap();
        let acc = DotGeneralAccumulation {
            alpha: ContractionScalar::F32(-1.25),
            ..DotGeneralAccumulation::overwrite(a.dtype()).unwrap()
        };
        let (got, want) = replay(&a, &b, acc, &|| {
            Tensor::from_vec_col_major(vec![m, n], vec![f32::NAN; m * n]).unwrap()
        });
        for (x, y) in got
            .as_slice::<f32>()
            .unwrap()
            .iter()
            .zip(want.as_slice::<f32>().unwrap())
        {
            assert!(x.is_finite());
            assert_eq!(x.to_bits(), y.to_bits());
        }

        #[cfg(feature = "dtype-c32")]
        {
            use num_complex::Complex32;
            let complex = |len, seed| {
                c64_data(len, seed)
                    .into_iter()
                    .map(|z| Complex32::new(z.re as f32, z.im as f32))
                    .collect()
            };
            let a = Tensor::from_vec_col_major(vec![m, k], complex(m * k, 1.0)).unwrap();
            let b = Tensor::from_vec_col_major(vec![k, n], complex(k * n, 2.0)).unwrap();
            for (lhs_conj, rhs_conj) in [(false, false), (true, false), (false, true), (true, true)]
            {
                let acc = DotGeneralAccumulation {
                    lhs_conj,
                    rhs_conj,
                    alpha: ContractionScalar::C32(Complex32::new(0.5, -0.25)),
                    ..DotGeneralAccumulation::overwrite(a.dtype()).unwrap()
                };
                let (got, want) = replay(&a, &b, acc, &|| {
                    Tensor::from_vec_col_major(
                        vec![m, n],
                        vec![Complex32::new(f32::NAN, f32::NAN); m * n],
                    )
                    .unwrap()
                });
                for (x, y) in got
                    .as_slice::<Complex32>()
                    .unwrap()
                    .iter()
                    .zip(want.as_slice::<Complex32>().unwrap())
                {
                    assert!(x.is_finite());
                    assert_eq!(
                        (x.re.to_bits(), x.im.to_bits()),
                        (y.re.to_bits(), y.im.to_bits()),
                        "{m}x{k}x{n} conj {lhs_conj}{rhs_conj}"
                    );
                }
            }
        }
    }
}

#[cfg(feature = "dtype-c32")]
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

fn pooled_engine(threads: usize) -> CpuEngine {
    let pool = crate::Pool::builder().threads(threads).build().unwrap();
    let engine = CpuEngine::new(pool);
    assert!(engine.has_team(), "expected reserved team of {threads}");
    engine
}

#[test]
fn small_kernel_hits_use_direct_replay_and_match_general_bitwise() {
    #[cfg(feature = "dtype-c32")]
    use num_complex::Complex32;
    #[cfg(any(feature = "dtype-c64", feature = "dtype-c32"))]
    use tenferro_tensor::DType;

    for threads in [1usize, 4] {
        let mut fast = if threads == 1 {
            CpuEngine::serial()
        } else {
            pooled_engine(threads)
        };
        let mut general = if threads == 1 {
            CpuEngine::serial()
        } else {
            pooled_engine(threads)
        };

        // f64 fixed-size kernels: n = 2, 3, 4, 5.
        for &n in &[2usize, 3, 4, 5] {
            let a = Tensor::from_vec_col_major(vec![n, n], f64_data(n * n, 1.5)).unwrap();
            let b = Tensor::from_vec_col_major(vec![n, n], f64_data(n * n, 2.5)).unwrap();
            let before_direct = fast.dot_l1.direct_runs();
            for alpha in [1.0, 0.5, -1.25] {
                let acc = DotGeneralAccumulation {
                    alpha: ContractionScalar::F64(alpha),
                    ..overwrite_f64()
                };
                for _ in 0..3 {
                    let mut got =
                        Tensor::from_vec_col_major(vec![n, n], vec![f64::NAN; n * n]).unwrap();
                    let mut want =
                        Tensor::from_vec_col_major(vec![n, n], vec![f64::NAN; n * n]).unwrap();
                    fast.dot_general_read_into_accum(
                        TensorRead::from_tensor(&a),
                        TensorRead::from_tensor(&b),
                        &matmul_config(),
                        acc,
                        TensorWrite::from_tensor(&mut got),
                    )
                    .unwrap();
                    general_into(&mut general, &a, &b, acc, &mut want);
                    assert_eq!(
                        bits_f64(&got),
                        bits_f64(&want),
                        "threads={threads} f64 n={n} alpha={alpha}"
                    );
                }
            }
            // First call fills; the remaining 8 calls hit direct SmallKernel replay.
            assert_eq!(
                fast.dot_l1.direct_runs() - before_direct,
                8,
                "threads={threads} f64 n={n} must use direct SmallKernel replay"
            );

            // Signed zeros (0.0 and -0.0, alpha = 1.0) pin the exact sign bit
            // against tcontract::strategy::small_gemm::matmul.
            let a_signed_zero = Tensor::from_vec_col_major(
                vec![n, n],
                (0..n * n)
                    .map(|i| if i % 2 == 0 { -0.0_f64 } else { 0.0_f64 })
                    .collect(),
            )
            .unwrap();
            let b_signed_zero =
                Tensor::from_vec_col_major(vec![n, n], vec![0.0_f64; n * n]).unwrap();
            let mut got_sz = Tensor::from_vec_col_major(vec![n, n], vec![f64::NAN; n * n]).unwrap();
            let mut want_sz =
                Tensor::from_vec_col_major(vec![n, n], vec![f64::NAN; n * n]).unwrap();
            let before_sz = fast.dot_l1.direct_runs();
            fast.dot_general_read_into(
                TensorRead::from_tensor(&a_signed_zero),
                TensorRead::from_tensor(&b_signed_zero),
                &matmul_config(),
                TensorWrite::from_tensor(&mut got_sz),
            )
            .unwrap();
            general_into(
                &mut general,
                &a_signed_zero,
                &b_signed_zero,
                overwrite_f64(),
                &mut want_sz,
            );
            assert_eq!(
                bits_f64(&got_sz),
                bits_f64(&want_sz),
                "threads={threads} f64 n={n} signed-zero sign bits must match small_gemm::matmul"
            );
            assert_eq!(fast.dot_l1.direct_runs() - before_sz, 1);

            // alpha == 0 with NaN inputs must take OutputOnly (never read inputs, no direct run).
            let a_nan = Tensor::from_vec_col_major(vec![n, n], vec![f64::NAN; n * n]).unwrap();
            let b_nan = Tensor::from_vec_col_major(vec![n, n], vec![f64::INFINITY; n * n]).unwrap();
            let mut got = Tensor::from_vec_col_major(vec![n, n], vec![f64::NAN; n * n]).unwrap();
            let mut want = Tensor::from_vec_col_major(vec![n, n], vec![f64::NAN; n * n]).unwrap();
            let acc_zero = DotGeneralAccumulation {
                alpha: ContractionScalar::F64(0.0),
                ..overwrite_f64()
            };
            let direct_before_zero = fast.dot_l1.direct_runs();
            fast.dot_general_read_into_accum(
                TensorRead::from_tensor(&a_nan),
                TensorRead::from_tensor(&b_nan),
                &matmul_config(),
                acc_zero,
                TensorWrite::from_tensor(&mut got),
            )
            .unwrap();
            general_into(&mut general, &a_nan, &b_nan, acc_zero, &mut want);
            assert_eq!(bits_f64(&got), bits_f64(&want));
            assert_eq!(
                fast.dot_l1.direct_runs(),
                direct_before_zero,
                "alpha == 0 must bypass direct replay"
            );
        }

        // c64 fixed-size kernels: n = 2, 3 with all conjugation flags.
        #[cfg(feature = "dtype-c64")]
        for &n in &[2usize, 3] {
            let a = Tensor::from_vec_col_major(vec![n, n], c64_data(n * n, 1.0)).unwrap();
            let b = Tensor::from_vec_col_major(vec![n, n], c64_data(n * n, 2.0)).unwrap();
            for (lhs_conj, rhs_conj) in [(false, false), (true, false), (false, true), (true, true)]
            {
                let acc = DotGeneralAccumulation {
                    lhs_conj,
                    rhs_conj,
                    alpha: ContractionScalar::C64(Complex64::new(0.5, -0.25)),
                    ..DotGeneralAccumulation::overwrite(DType::C64).unwrap()
                };
                let before_direct = fast.dot_l1.direct_runs();
                for _ in 0..3 {
                    let nan = vec![Complex64::new(f64::NAN, f64::NAN); n * n];
                    let mut got = Tensor::from_vec_col_major(vec![n, n], nan.clone()).unwrap();
                    let mut want = Tensor::from_vec_col_major(vec![n, n], nan).unwrap();
                    fast.dot_general_read_into_accum(
                        TensorRead::from_tensor(&a),
                        TensorRead::from_tensor(&b),
                        &matmul_config(),
                        acc,
                        TensorWrite::from_tensor(&mut got),
                    )
                    .unwrap();
                    general_into(&mut general, &a, &b, acc, &mut want);
                    assert_eq!(
                        bits_c64(&got),
                        bits_c64(&want),
                        "threads={threads} c64 n={n} conj={lhs_conj}{rhs_conj}"
                    );
                }
                assert_eq!(
                    fast.dot_l1.direct_runs() - before_direct,
                    2,
                    "threads={threads} c64 n={n} conj={lhs_conj}{rhs_conj} must use direct replay"
                );
            }
        }

        // f32 and c32 fixed-size kernels: n = 2, 3.
        #[cfg(feature = "dtype-c32")]
        for &n in &[2usize, 3] {
            let a32 = Tensor::from_vec_col_major(
                vec![n, n],
                f64_data(n * n, 1.0).into_iter().map(|x| x as f32).collect(),
            )
            .unwrap();
            let b32 = Tensor::from_vec_col_major(
                vec![n, n],
                f64_data(n * n, 2.0).into_iter().map(|x| x as f32).collect(),
            )
            .unwrap();
            let to_c32 = |v: Vec<Complex64>| -> Vec<Complex32> {
                v.into_iter()
                    .map(|z| Complex32::new(z.re as f32, z.im as f32))
                    .collect()
            };
            let ac32 =
                Tensor::from_vec_col_major(vec![n, n], to_c32(c64_data(n * n, 1.0))).unwrap();
            let bc32 =
                Tensor::from_vec_col_major(vec![n, n], to_c32(c64_data(n * n, 2.0))).unwrap();
            for (a, b) in [(&a32, &b32), (&ac32, &bc32)] {
                let dtype = a.dtype();
                let acc = DotGeneralAccumulation::overwrite(dtype).unwrap();
                let mut want = match dtype {
                    DType::F32 => Tensor::from_vec_col_major(vec![n, n], vec![0.0_f32; n * n]),
                    _ => Tensor::from_vec_col_major(
                        vec![n, n],
                        vec![Complex32::new(0.0, 0.0); n * n],
                    ),
                }
                .unwrap();
                let view = match dtype {
                    DType::F32 => TensorView::F32(a.as_typed::<f32>().unwrap().as_view()),
                    _ => TensorView::C32(a.as_typed::<Complex32>().unwrap().as_view()),
                };
                general
                    .dot_general_read_into_accum(
                        TensorRead::from_view(view),
                        TensorRead::from_tensor(b),
                        &matmul_config(),
                        acc,
                        TensorWrite::from_tensor(&mut want),
                    )
                    .unwrap();
                let before_direct = fast.dot_l1.direct_runs();
                for _ in 0..3 {
                    let mut got = match dtype {
                        DType::F32 => Tensor::from_vec_col_major(vec![n, n], vec![f32::NAN; n * n]),
                        _ => Tensor::from_vec_col_major(
                            vec![n, n],
                            vec![Complex32::new(f32::NAN, f32::NAN); n * n],
                        ),
                    }
                    .unwrap();
                    fast.dot_general_read_into_accum(
                        TensorRead::from_tensor(a),
                        TensorRead::from_tensor(b),
                        &matmul_config(),
                        acc,
                        TensorWrite::from_tensor(&mut got),
                    )
                    .unwrap();
                    match dtype {
                        DType::F32 => assert_eq!(
                            got.as_slice::<f32>()
                                .unwrap()
                                .iter()
                                .map(|v| v.to_bits())
                                .collect::<Vec<_>>(),
                            want.as_slice::<f32>()
                                .unwrap()
                                .iter()
                                .map(|v| v.to_bits())
                                .collect::<Vec<_>>(),
                        ),
                        _ => assert_eq!(
                            got.as_slice::<Complex32>()
                                .unwrap()
                                .iter()
                                .map(|z| (z.re.to_bits(), z.im.to_bits()))
                                .collect::<Vec<_>>(),
                            want.as_slice::<Complex32>()
                                .unwrap()
                                .iter()
                                .map(|z| (z.re.to_bits(), z.im.to_bits()))
                                .collect::<Vec<_>>(),
                        ),
                    }
                }
                assert_eq!(fast.dot_l1.direct_runs() - before_direct, 2);
            }
        }
    }
}

#[test]
fn pooled_engine_small_rank2_direct_replay_matches_general_and_respects_policy() {
    use crate::{CpuBatchPolicy, CpuBatchStrategy};

    let mut fast = pooled_engine(4);

    // Kernels (n=2..=5) and General (n=6, 8, 13, 19, 26, 30) on the same 4-thread
    // engine: call 0 is a fill that replays the plan on the 4-thread engine; every
    // subsequent warm hit must equal that fill output bitwise.
    for &n in &[2usize, 3, 4, 5, 6, 8, 13, 19, 26, 30] {
        let a = Tensor::from_vec_col_major(vec![n, n], f64_data(n * n, 1.0)).unwrap();
        let b = Tensor::from_vec_col_major(vec![n, n], f64_data(n * n, 2.0)).unwrap();

        let fills_before = fast.dot_l1.stats().fills;
        let direct_before = fast.dot_l1.direct_runs();
        let mut fill_out = Tensor::from_vec_col_major(vec![n, n], vec![f64::NAN; n * n]).unwrap();
        fast.dot_general_read_into(
            TensorRead::from_tensor(&a),
            TensorRead::from_tensor(&b),
            &matmul_config(),
            TensorWrite::from_tensor(&mut fill_out),
        )
        .unwrap();
        assert_eq!(
            fast.dot_l1.stats().fills - fills_before,
            1,
            "4T f64 n={n} first call must be a plan-replaying fill"
        );
        assert_eq!(
            fast.dot_l1.direct_runs(),
            direct_before,
            "4T f64 n={n} fill must replay the plan rather than direct"
        );
        let fill_bits = bits_f64(&fill_out);

        for call in 1..=2 {
            let mut hit_out =
                Tensor::from_vec_col_major(vec![n, n], vec![f64::NAN; n * n]).unwrap();
            fast.dot_general_read_into(
                TensorRead::from_tensor(&a),
                TensorRead::from_tensor(&b),
                &matmul_config(),
                TensorWrite::from_tensor(&mut hit_out),
            )
            .unwrap();
            assert_eq!(
                bits_f64(&hit_out),
                fill_bits,
                "4T f64 n={n} hit {call} must match 4T fill bitwise"
            );
        }
    }
    assert!(
        fast.dot_l1.direct_runs() > 0,
        "4T small rank-2 hits must exercise direct replay"
    );

    // Forcing BatchStrategy::Inner disables direct Faer replay on a 4T engine;
    // restoring Auto re-classifies and re-enables direct replay.
    let mut policy_engine = pooled_engine(4);
    let a8 = Tensor::from_vec_col_major(vec![8, 8], f64_data(64, 1.0)).unwrap();
    let b8 = Tensor::from_vec_col_major(vec![8, 8], f64_data(64, 2.0)).unwrap();
    let mut out8 = Tensor::from_vec_col_major(vec![8, 8], vec![0.0_f64; 64]).unwrap();
    // Warm n = 8 under Auto so the L1 slot starts with DirectReplay::Faer.
    for _ in 0..2 {
        policy_engine
            .dot_general_read_into(
                TensorRead::from_tensor(&a8),
                TensorRead::from_tensor(&b8),
                &matmul_config(),
                TensorWrite::from_tensor(&mut out8),
            )
            .unwrap();
    }
    assert_eq!(policy_engine.dot_l1.direct_runs(), 1);

    policy_engine.set_batch_policy(CpuBatchPolicy::new(CpuBatchStrategy::Inner));
    let before_inner = policy_engine.dot_l1.direct_runs();
    for _ in 0..2 {
        policy_engine
            .dot_general_read_into(
                TensorRead::from_tensor(&a8),
                TensorRead::from_tensor(&b8),
                &matmul_config(),
                TensorWrite::from_tensor(&mut out8),
            )
            .unwrap();
    }
    assert_eq!(
        policy_engine.dot_l1.direct_runs(),
        before_inner,
        "forced Inner policy on 4T must not bypass the team for SmallGemm::General"
    );

    // SmallGemm::Kernel (n = 4) with 1 item is always serial even under Inner.
    let a4 = Tensor::from_vec_col_major(vec![4, 4], f64_data(16, 1.0)).unwrap();
    let b4 = Tensor::from_vec_col_major(vec![4, 4], f64_data(16, 2.0)).unwrap();
    let mut out4 = Tensor::from_vec_col_major(vec![4, 4], vec![0.0_f64; 16]).unwrap();
    let before_n4_inner = policy_engine.dot_l1.direct_runs();
    for _ in 0..2 {
        policy_engine
            .dot_general_read_into(
                TensorRead::from_tensor(&a4),
                TensorRead::from_tensor(&b4),
                &matmul_config(),
                TensorWrite::from_tensor(&mut out4),
            )
            .unwrap();
    }
    assert_eq!(
        policy_engine.dot_l1.direct_runs() - before_n4_inner,
        1,
        "1-item SmallGemm::Kernel stays direct even under Inner"
    );

    // Restoring Auto re-classifies n = 8 on the first call and resumes direct hits.
    policy_engine.set_batch_policy(CpuBatchPolicy::default());
    policy_engine
        .dot_general_read_into(
            TensorRead::from_tensor(&a8),
            TensorRead::from_tensor(&b8),
            &matmul_config(),
            TensorWrite::from_tensor(&mut out8),
        )
        .unwrap();
    let before_restored = policy_engine.dot_l1.direct_runs();
    policy_engine
        .dot_general_read_into(
            TensorRead::from_tensor(&a8),
            TensorRead::from_tensor(&b8),
            &matmul_config(),
            TensorWrite::from_tensor(&mut out8),
        )
        .unwrap();
    assert_eq!(
        policy_engine.dot_l1.direct_runs() - before_restored,
        1,
        "restoring Auto must resume direct replay"
    );

    // A large matrix that exceeds the parallel threshold must NOT take direct replay on 4T,
    // and its warm hits must still match its 4T fill bitwise.
    let big = 128usize;
    let a_big = Tensor::from_vec_col_major(vec![big, big], f64_data(big * big, 1.0)).unwrap();
    let b_big = Tensor::from_vec_col_major(vec![big, big], f64_data(big * big, 2.0)).unwrap();
    let mut fill_big =
        Tensor::from_vec_col_major(vec![big, big], vec![f64::NAN; big * big]).unwrap();
    let before_big = fast.dot_l1.direct_runs();
    fast.dot_general_read_into(
        TensorRead::from_tensor(&a_big),
        TensorRead::from_tensor(&b_big),
        &matmul_config(),
        TensorWrite::from_tensor(&mut fill_big),
    )
    .unwrap();
    let fill_big_bits = bits_f64(&fill_big);
    for _ in 0..2 {
        let mut out_big =
            Tensor::from_vec_col_major(vec![big, big], vec![f64::NAN; big * big]).unwrap();
        fast.dot_general_read_into(
            TensorRead::from_tensor(&a_big),
            TensorRead::from_tensor(&b_big),
            &matmul_config(),
            TensorWrite::from_tensor(&mut out_big),
        )
        .unwrap();
        assert_eq!(bits_f64(&out_big), fill_big_bits, "4T f64 n={big}");
    }
    assert_eq!(
        fast.dot_l1.direct_runs(),
        before_big,
        "large parallelizable rank-2 GEMM must keep team plan replay"
    );
}

#[cfg(feature = "ledger")]
#[test]
fn pooled_engine_direct_l1_hit_mints_no_token() {
    let mut engine = pooled_engine(4);
    for &n in &[4usize, 8, 13] {
        let a = Tensor::from_vec_col_major(vec![n, n], f64_data(n * n, 1.0)).unwrap();
        let b = Tensor::from_vec_col_major(vec![n, n], f64_data(n * n, 2.0)).unwrap();
        let mut out = Tensor::from_vec_col_major(vec![n, n], vec![0.0_f64; n * n]).unwrap();
        // Warm fill mints one token.
        engine
            .dot_general_read_into(
                TensorRead::from_tensor(&a),
                TensorRead::from_tensor(&b),
                &matmul_config(),
                TensorWrite::from_tensor(&mut out),
            )
            .unwrap();
        let _ = engine.take_ledger_roots();

        // Warm direct hits must mint zero tokens.
        for _ in 0..4 {
            engine
                .dot_general_read_into(
                    TensorRead::from_tensor(&a),
                    TensorRead::from_tensor(&b),
                    &matmul_config(),
                    TensorWrite::from_tensor(&mut out),
                )
                .unwrap();
        }
        assert!(
            engine.take_ledger_roots().is_empty(),
            "warm direct L1 hit at n={n} must not mint a threadteam token"
        );

        // Negative control: beta != 0 replays the plan and mints a token.
        let acc = DotGeneralAccumulation {
            beta: ContractionScalar::F64(1.0),
            ..overwrite_f64()
        };
        engine
            .dot_general_read_into_accum(
                TensorRead::from_tensor(&a),
                TensorRead::from_tensor(&b),
                &matmul_config(),
                acc,
                TensorWrite::from_tensor(&mut out),
            )
            .unwrap();
        assert!(
            !engine.take_ledger_roots().is_empty(),
            "beta != 0 replay must still mint a token"
        );
    }
}

#[test]
fn l1_direct_replay_is_bit_identical_for_n_2_to_13_f32_and_f64() {
    #[cfg(feature = "dtype-c32")]
    use num_complex::Complex32;
    #[cfg(any(feature = "dtype-c64", feature = "dtype-f32"))]
    use tenferro_tensor::DType;

    for threads in [1usize, 4] {
        let mut fast = if threads == 1 {
            CpuEngine::serial()
        } else {
            pooled_engine(threads)
        };
        let mut general = if threads == 1 {
            CpuEngine::serial()
        } else {
            pooled_engine(threads)
        };

        for n in 2usize..=13 {
            // f64
            let a64 = Tensor::from_vec_col_major(vec![n, n], f64_data(n * n, 1.25)).unwrap();
            let b64 = Tensor::from_vec_col_major(vec![n, n], f64_data(n * n, 2.75)).unwrap();
            let mut want64 = Tensor::from_vec_col_major(vec![n, n], vec![f64::NAN; n * n]).unwrap();
            general_into(&mut general, &a64, &b64, overwrite_f64(), &mut want64);
            let before = fast.dot_l1.direct_runs();
            let mut fill_bits64 = Vec::new();
            for call in 0..3 {
                let mut got =
                    Tensor::from_vec_col_major(vec![n, n], vec![f64::NAN; n * n]).unwrap();
                fast.dot_general_read_into(
                    TensorRead::from_tensor(&a64),
                    TensorRead::from_tensor(&b64),
                    &matmul_config(),
                    TensorWrite::from_tensor(&mut got),
                )
                .unwrap();
                let got_bits = bits_f64(&got);
                if call == 0 {
                    fill_bits64 = got_bits.clone();
                } else {
                    assert_eq!(
                        got_bits, fill_bits64,
                        "threads={threads} f64 n={n} call={call} vs fill"
                    );
                }
                assert_eq!(
                    got_bits,
                    bits_f64(&want64),
                    "threads={threads} f64 n={n} call={call}"
                );
            }
            if threads == 1 {
                assert_eq!(
                    fast.dot_l1.direct_runs() - before,
                    2,
                    "serial f64 n={n} must hit direct replay on warm calls"
                );
            }
        }

        #[cfg(feature = "dtype-f32")]
        for n in 2usize..=13 {
            let a32 = Tensor::from_vec_col_major(
                vec![n, n],
                f64_data(n * n, 1.25)
                    .into_iter()
                    .map(|x| x as f32)
                    .collect(),
            )
            .unwrap();
            let b32 = Tensor::from_vec_col_major(
                vec![n, n],
                f64_data(n * n, 2.75)
                    .into_iter()
                    .map(|x| x as f32)
                    .collect(),
            )
            .unwrap();
            let mut want32 = Tensor::from_vec_col_major(vec![n, n], vec![f32::NAN; n * n]).unwrap();
            general
                .dot_general_read_into_accum(
                    TensorRead::from_view(TensorView::F32(
                        a32.as_typed::<f32>().unwrap().as_view(),
                    )),
                    TensorRead::from_tensor(&b32),
                    &matmul_config(),
                    DotGeneralAccumulation::overwrite(DType::F32).unwrap(),
                    TensorWrite::from_tensor(&mut want32),
                )
                .unwrap();
            let want32_bits: Vec<u32> = want32
                .as_slice::<f32>()
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect();
            let before = fast.dot_l1.direct_runs();
            let mut fill_bits32 = Vec::new();
            for call in 0..3 {
                let mut got =
                    Tensor::from_vec_col_major(vec![n, n], vec![f32::NAN; n * n]).unwrap();
                fast.dot_general_read_into(
                    TensorRead::from_tensor(&a32),
                    TensorRead::from_tensor(&b32),
                    &matmul_config(),
                    TensorWrite::from_tensor(&mut got),
                )
                .unwrap();
                let got_bits: Vec<u32> = got
                    .as_slice::<f32>()
                    .unwrap()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect();
                if call == 0 {
                    fill_bits32 = got_bits.clone();
                } else {
                    assert_eq!(
                        got_bits, fill_bits32,
                        "threads={threads} f32 n={n} call={call} vs fill"
                    );
                }
                assert_eq!(
                    got_bits, want32_bits,
                    "threads={threads} f32 n={n} call={call}"
                );
            }
            if threads == 1 {
                assert_eq!(
                    fast.dot_l1.direct_runs() - before,
                    2,
                    "serial f32 n={n} must hit direct replay on warm calls"
                );
            }
        }

        #[cfg(feature = "dtype-c64")]
        for n in 2usize..=13 {
            let ac64 = Tensor::from_vec_col_major(vec![n, n], c64_data(n * n, 1.25)).unwrap();
            let bc64 = Tensor::from_vec_col_major(vec![n, n], c64_data(n * n, 2.75)).unwrap();
            let mut want_c64 = Tensor::from_vec_col_major(
                vec![n, n],
                vec![Complex64::new(f64::NAN, f64::NAN); n * n],
            )
            .unwrap();
            general_into(
                &mut general,
                &ac64,
                &bc64,
                DotGeneralAccumulation::overwrite(DType::C64).unwrap(),
                &mut want_c64,
            );
            let before = fast.dot_l1.direct_runs();
            let mut fill_bits_c64 = Vec::new();
            for call in 0..3 {
                let mut got = Tensor::from_vec_col_major(
                    vec![n, n],
                    vec![Complex64::new(f64::NAN, f64::NAN); n * n],
                )
                .unwrap();
                fast.dot_general_read_into(
                    TensorRead::from_tensor(&ac64),
                    TensorRead::from_tensor(&bc64),
                    &matmul_config(),
                    TensorWrite::from_tensor(&mut got),
                )
                .unwrap();
                let got_bits = bits_c64(&got);
                if call == 0 {
                    fill_bits_c64 = got_bits.clone();
                } else {
                    assert_eq!(
                        got_bits, fill_bits_c64,
                        "threads={threads} c64 n={n} call={call} vs fill"
                    );
                }
                assert_eq!(
                    got_bits,
                    bits_c64(&want_c64),
                    "threads={threads} c64 n={n} call={call}"
                );
            }
            if threads == 1 {
                assert_eq!(
                    fast.dot_l1.direct_runs() - before,
                    2,
                    "serial c64 n={n} must hit direct replay on warm calls"
                );
            }
        }

        #[cfg(feature = "dtype-c32")]
        for n in 2usize..=13 {
            let to_c32 = |v: Vec<Complex64>| -> Vec<Complex32> {
                v.into_iter()
                    .map(|z| Complex32::new(z.re as f32, z.im as f32))
                    .collect()
            };
            let ac32 =
                Tensor::from_vec_col_major(vec![n, n], to_c32(c64_data(n * n, 1.25))).unwrap();
            let bc32 =
                Tensor::from_vec_col_major(vec![n, n], to_c32(c64_data(n * n, 2.75))).unwrap();
            let mut want_c32 = Tensor::from_vec_col_major(
                vec![n, n],
                vec![Complex32::new(f32::NAN, f32::NAN); n * n],
            )
            .unwrap();
            general
                .dot_general_read_into_accum(
                    TensorRead::from_view(TensorView::C32(
                        ac32.as_typed::<Complex32>().unwrap().as_view(),
                    )),
                    TensorRead::from_tensor(&bc32),
                    &matmul_config(),
                    DotGeneralAccumulation::overwrite(DType::C32).unwrap(),
                    TensorWrite::from_tensor(&mut want_c32),
                )
                .unwrap();
            let want_c32_bits: Vec<(u32, u32)> = want_c32
                .as_slice::<Complex32>()
                .unwrap()
                .iter()
                .map(|z| (z.re.to_bits(), z.im.to_bits()))
                .collect();
            let before = fast.dot_l1.direct_runs();
            let mut fill_bits_c32 = Vec::new();
            for call in 0..3 {
                let mut got = Tensor::from_vec_col_major(
                    vec![n, n],
                    vec![Complex32::new(f32::NAN, f32::NAN); n * n],
                )
                .unwrap();
                fast.dot_general_read_into(
                    TensorRead::from_tensor(&ac32),
                    TensorRead::from_tensor(&bc32),
                    &matmul_config(),
                    TensorWrite::from_tensor(&mut got),
                )
                .unwrap();
                let got_bits: Vec<(u32, u32)> = got
                    .as_slice::<Complex32>()
                    .unwrap()
                    .iter()
                    .map(|z| (z.re.to_bits(), z.im.to_bits()))
                    .collect();
                if call == 0 {
                    fill_bits_c32 = got_bits.clone();
                } else {
                    assert_eq!(
                        got_bits, fill_bits_c32,
                        "threads={threads} c32 n={n} call={call} vs fill"
                    );
                }
                assert_eq!(
                    got_bits, want_c32_bits,
                    "threads={threads} c32 n={n} call={call}"
                );
            }
            if threads == 1 {
                assert_eq!(
                    fast.dot_l1.direct_runs() - before,
                    2,
                    "serial c32 n={n} must hit direct replay on warm calls"
                );
            }
        }
    }
}
