//! Per-variant derived fragments for eager backward (tenferro-rs#2797).

use crate::{EagerRuntime, EagerTensor, Tensor};
use tenferro_cpu::CpuEngine;

fn vec_f64(ctx: &std::sync::Arc<EagerRuntime>, values: &[f64]) -> EagerTensor {
    ctx.variable_from(Tensor::from_vec_col_major(vec![values.len()], values.to_vec()).unwrap())
        .unwrap()
}

fn vec_f32(ctx: &std::sync::Arc<EagerRuntime>, values: &[f32]) -> EagerTensor {
    ctx.variable_from(Tensor::from_vec_col_major(vec![values.len()], values.to_vec()).unwrap())
        .unwrap()
}

fn grad_f64(x: &EagerTensor) -> Vec<f64> {
    x.grad()
        .unwrap()
        .unwrap()
        .as_slice::<f64>()
        .unwrap()
        .to_vec()
}

fn fragments(ctx: &std::sync::Arc<EagerRuntime>) -> tenferro_tensor::CacheStats {
    ctx.cache_stats().unwrap().variant_fragments
}

fn backward_of(
    ctx: &std::sync::Arc<EagerRuntime>,
    x: &EagerTensor,
    f: impl Fn(&mut crate::EagerSession<'_>, &EagerTensor) -> crate::Result<EagerTensor>,
) {
    let loss = ctx
        .with_eager_session(&mut CpuEngine::serial(), |s| {
            let y = f(s, x)?;
            s.reduce_sum(&y, None)
        })
        .unwrap();
    ctx.with_eager_session(&mut CpuEngine::serial(), |s| s.backward(&loss))
        .unwrap();
}

/// Two graphs that differ in exactly one node's variant each hit their own
/// fragment; neither reuses the other's.
#[test]
fn graphs_differing_in_one_variant_never_share_a_fragment() {
    let ctx = EagerRuntime::new().unwrap();
    let xs = [0.3_f64, -0.5, 0.8];

    // Graph A: sum(exp(x)).
    let a = vec_f64(&ctx, &xs);
    backward_of(&ctx, &a, |s, x| s.exp(x));
    let after_a = fragments(&ctx);
    assert_eq!(
        after_a.misses, 2,
        "exp and reduce_sum are derived once each"
    );
    for (g, x) in grad_f64(&a).iter().zip(xs) {
        assert!((g - x.exp()).abs() < 1e-12);
    }

    // Graph B differs from A only in the unary node: tanh instead of exp.
    let b = vec_f64(&ctx, &xs);
    backward_of(&ctx, &b, |s, x| s.tanh(x));
    let after_b = fragments(&ctx);
    assert_eq!(after_b.misses, after_a.misses + 1, "only tanh is new");
    assert_eq!(after_b.hits, after_a.hits + 1, "reduce_sum is shared");
    for (g, x) in grad_f64(&b).iter().zip(xs) {
        let want = 1.0 - x.tanh() * x.tanh();
        assert!((g - want).abs() < 1e-12, "tanh gradient, not exp's");
    }

    // Re-running each hits only its own fragment: no new derivations.
    let c = vec_f64(&ctx, &xs);
    backward_of(&ctx, &c, |s, x| s.exp(x));
    let d = vec_f64(&ctx, &xs);
    backward_of(&ctx, &d, |s, x| s.tanh(x));
    assert_eq!(fragments(&ctx).misses, after_b.misses);
    assert_eq!(grad_f64(&c), grad_f64(&a));
    assert_eq!(grad_f64(&d), grad_f64(&b));
}

/// dtype, rank and activity each split a variant.
#[test]
fn dtype_rank_and_activity_are_part_of_the_variant() {
    let ctx = EagerRuntime::new().unwrap();
    let f64x = vec_f64(&ctx, &[0.1, 0.2]);
    backward_of(&ctx, &f64x, |s, x| s.exp(x));
    let base = fragments(&ctx).misses;

    // Same op and rank, other dtype: a new variant.
    let f32x = vec_f32(&ctx, &[0.1, 0.2]);
    let loss = ctx
        .with_eager_session(&mut CpuEngine::serial(), |s| {
            let y = s.exp(&f32x)?;
            s.reduce_sum(&y, None)
        })
        .unwrap();
    ctx.with_eager_session(&mut CpuEngine::serial(), |s| s.backward(&loss))
        .unwrap();
    assert_eq!(
        fragments(&ctx).misses,
        base + 2,
        "f32 exp and f32 reduce_sum"
    );

    // Same op and dtype, other rank: a new variant.
    let before = fragments(&ctx).misses;
    let matrix = ctx
        .variable_from(
            Tensor::from_vec_col_major(vec![2, 2], vec![0.1_f64, 0.2, 0.3, 0.4]).unwrap(),
        )
        .unwrap();
    backward_of(&ctx, &matrix, |s, x| s.exp(x));
    assert_eq!(
        fragments(&ctx).misses,
        before + 2,
        "rank-2 exp and reduce_sum"
    );

    // Activity: mul with both inputs active vs only the left one.
    let both_l = vec_f64(&ctx, &[1.0, 2.0]);
    let both_r = vec_f64(&ctx, &[3.0, 4.0]);
    let before = fragments(&ctx).misses;
    let loss = ctx
        .with_eager_session(&mut CpuEngine::serial(), |s| {
            let y = s.mul(&both_l, &both_r)?;
            s.reduce_sum(&y, None)
        })
        .unwrap();
    ctx.with_eager_session(&mut CpuEngine::serial(), |s| s.backward(&loss))
        .unwrap();
    assert_eq!(
        fragments(&ctx).misses,
        before + 1,
        "mul(both active) is new"
    );
    let one_l = vec_f64(&ctx, &[1.0, 2.0]);
    let constant = ctx
        .constant_from(Tensor::from_vec_col_major(vec![2], vec![3.0_f64, 4.0]).unwrap())
        .unwrap();
    let before = fragments(&ctx).misses;
    let loss = ctx
        .with_eager_session(&mut CpuEngine::serial(), |s| {
            let y = s.mul(&one_l, &constant)?;
            s.reduce_sum(&y, None)
        })
        .unwrap();
    ctx.with_eager_session(&mut CpuEngine::serial(), |s| s.backward(&loss))
        .unwrap();
    assert_eq!(
        fragments(&ctx).misses,
        before + 1,
        "mul(left active) is a different variant from mul(both active)"
    );
    assert_eq!(grad_f64(&one_l), vec![3.0, 4.0]);
    assert_eq!(grad_f64(&both_l), vec![3.0, 4.0]);
    assert_eq!(grad_f64(&both_r), vec![1.0, 2.0]);
}

/// Eager backward of `x * w` with only `x` requiring a gradient dispatches
/// the multiply of `x`'s cotangent (`ct * w`) and none for `w`'s (`ct * x`)
/// (#2783). With both inputs active the same engine sees both multiplies, so the
/// counter does observe the second side when it runs.
/// This checks end-to-end dispatch after pruning. The unpruned structural test
/// in `semantic_transform::tests` detects a regression in rule-level gating;
/// pruning could keep this dispatch check green even if that gating regressed.
#[test]
fn backward_dispatches_no_multiply_for_an_inactive_mul_input() {
    use crate::eager_backend::RecordingEngine;
    use std::sync::{atomic::AtomicUsize, Arc};

    let ctx = EagerRuntime::new().unwrap();
    let mut engine = RecordingEngine::new(Arc::new(AtomicUsize::new(0)));
    let seed = ctx
        .constant_from(Tensor::from_vec_col_major(vec![3], vec![1.0_f64; 3]).unwrap())
        .unwrap();
    let product_backward = |engine: &mut RecordingEngine, lhs: &EagerTensor, rhs: &EagerTensor| {
        let product = ctx.with_eager_session(engine, |s| s.mul(lhs, rhs)).unwrap();
        assert_eq!(engine.take_multiplies(), 1, "the forward product");
        ctx.with_eager_session(engine, |s| s.backward_with(&product, &seed))
            .unwrap();
        engine.take_multiplies()
    };

    let x = vec_f64(&ctx, &[1.0, 2.0, 3.0]);
    let w = ctx
        .constant_from(Tensor::from_vec_col_major(vec![3], vec![4.0_f64, 5.0, 6.0]).unwrap())
        .unwrap();
    assert_eq!(
        product_backward(&mut engine, &x, &w),
        1,
        "only ct * w runs; the inactive side's ct * x is never dispatched"
    );
    assert_eq!(grad_f64(&x), vec![4.0, 5.0, 6.0]);

    let rhs_only = vec_f64(&ctx, &[1.0, 2.0, 3.0]);
    assert_eq!(product_backward(&mut engine, &w, &rhs_only), 1);
    assert_eq!(grad_f64(&rhs_only), vec![4.0, 5.0, 6.0]);

    let lhs = vec_f64(&ctx, &[1.0, 2.0, 3.0]);
    let rhs = vec_f64(&ctx, &[4.0, 5.0, 6.0]);
    assert_eq!(
        product_backward(&mut engine, &lhs, &rhs),
        2,
        "both sides active: ct * rhs and ct * lhs"
    );
    assert_eq!(grad_f64(&lhs), vec![4.0, 5.0, 6.0]);
    assert_eq!(grad_f64(&rhs), vec![1.0, 2.0, 3.0]);
}

/// The table is bounded by the variant set, not by the number of shapes.
#[test]
fn fragments_do_not_grow_with_distinct_shapes() {
    let ctx = EagerRuntime::new().unwrap();
    for n in 2..=25_usize {
        let values: Vec<f64> = (0..n).map(|i| i as f64 * 0.1).collect();
        let x = vec_f64(&ctx, &values);
        backward_of(&ctx, &x, |s, x| s.exp(x));
        assert_eq!(grad_f64(&x).len(), n);
    }
    let stats = fragments(&ctx);
    assert_eq!(stats.entries, 2, "exp and reduce_sum, whatever the length");
    assert_eq!(stats.misses, 2);
    assert!(
        ctx.variant_table.max_prepared_per_fragment()
            <= super::super::variants::PREPARED_PER_FRAGMENT,
        "the shape-specialized memo of a fragment is capped"
    );
}

/// An open-ended attribute (here a reshape target) is why the table is bounded.
#[test]
fn the_table_evicts_oldest_published_fragments() {
    let ctx = EagerRuntime::new().unwrap();
    ctx.variant_table.set_limit_for_test(3).unwrap();
    for n in 1..=6_usize {
        let values: Vec<f64> = (0..n * 2).map(|i| i as f64 * 0.1).collect();
        let x = vec_f64(&ctx, &values);
        backward_of(&ctx, &x, |s, x| s.reshape(x, [n, 2]));
    }
    let stats = fragments(&ctx);
    assert!(stats.entries <= 3);
    assert!(stats.evictions > 0);
}

/// A clear retires the table: the next use derives once.
#[test]
fn clearing_the_table_rederives_once() {
    let ctx = EagerRuntime::new().unwrap();
    let x = vec_f64(&ctx, &[0.5, 0.6]);
    backward_of(&ctx, &x, |s, x| s.exp(x));
    assert_eq!(fragments(&ctx).entries, 2);
    ctx.clear_caches().unwrap();
    assert_eq!(fragments(&ctx).entries, 0);
    let y = vec_f64(&ctx, &[0.5, 0.6]);
    backward_of(&ctx, &y, |s, x| s.exp(x));
    let stats = fragments(&ctx);
    assert_eq!((stats.entries, stats.misses), (2, 2));
    assert_eq!(grad_f64(&x), grad_f64(&y));
}

/// A backward whose structure is new on every call but whose variants are known
/// performs no replay, no AD transform and no lowering.
#[test]
fn a_new_structure_over_known_variants_derives_nothing() {
    let ctx = EagerRuntime::new().unwrap();
    let chain = |bits: u32| {
        let x = ctx
            .variable_from(
                Tensor::from_vec_col_major(vec![2, 2], vec![0.1_f64, 0.2, 0.3, 0.4]).unwrap(),
            )
            .unwrap();
        let loss = ctx
            .with_eager_session(&mut CpuEngine::serial(), |s| {
                let mut v = x.clone();
                for b in 0..6 {
                    v = if (bits >> b) & 1 == 1 {
                        s.exp(&v)?
                    } else {
                        s.tanh(&v)?
                    };
                }
                s.reduce_sum(&v, None)
            })
            .unwrap();
        ctx.with_eager_session(&mut CpuEngine::serial(), |s| s.backward(&loss))
            .unwrap();
        grad_f64(&x)
    };
    chain(0b101010);
    chain(0b010101);
    let derived = fragments(&ctx).misses;
    let transforms = ctx.cache_stats().unwrap().ad_transforms.misses;
    let lowerings = tenferro_runtime::prepare_lowering_count();
    for bits in 0..64 {
        chain(bits);
    }
    assert_eq!(
        fragments(&ctx).misses,
        derived,
        "no variant is derived again"
    );
    assert_eq!(ctx.cache_stats().unwrap().ad_transforms.misses, transforms);
    assert_eq!(ctx.semantic_replay_count(), 0);
    assert_eq!(
        tenferro_runtime::prepare_lowering_count(),
        lowerings,
        "no lowering after warm-up"
    );
}

/// Gradients through a mixed graph equal the whole-journal (functional) path.
#[test]
fn backward_matches_the_functional_gradient_on_a_mixed_graph() {
    let ctx = EagerRuntime::new().unwrap();
    let x = ctx
        .variable_from(
            Tensor::from_vec_col_major(vec![3, 2], vec![0.1_f64, 0.2, 0.3, 0.4, 0.5, 0.6]).unwrap(),
        )
        .unwrap();
    let w = ctx
        .variable_from(
            Tensor::from_vec_col_major(vec![2, 3], vec![0.7_f64, -0.2, 0.1, 0.9, 0.3, -0.4])
                .unwrap(),
        )
        .unwrap();
    let bias = ctx
        .variable_from(Tensor::from_vec_col_major(vec![3], vec![0.05_f64, 0.1, -0.1]).unwrap())
        .unwrap();
    let loss = ctx
        .with_eager_session(&mut CpuEngine::serial(), |s| {
            let h = s.matmul(&x, &w)?; // [3,3]
            let h = s.add(&h, &bias)?; // broadcast
            let h = s.tanh(&h)?;
            let h = s.mul(&h, &h)?;
            s.reduce_sum(&h, None)
        })
        .unwrap();
    let expected = ctx
        .with_eager_session(&mut CpuEngine::serial(), |s| {
            crate::Result::Ok((
                s.grad(&loss, &x)?,
                s.grad(&loss, &w)?,
                s.grad(&loss, &bias)?,
            ))
        })
        .unwrap();
    ctx.with_eager_session(&mut CpuEngine::serial(), |s| s.backward(&loss))
        .unwrap();
    assert_eq!(
        ctx.semantic_replay_count(),
        0,
        "neither the three functional grads nor backward replay"
    );
    assert!(
        fragments(&ctx).misses >= 5,
        "backward ran per-variant fragments, not the fallback"
    );
    for (leaf, want) in [(&x, &expected.0), (&w, &expected.1), (&bias, &expected.2)] {
        let got = leaf.grad().unwrap().unwrap();
        let want = want.value().unwrap();
        for (g, w) in got
            .as_slice::<f64>()
            .unwrap()
            .iter()
            .zip(want.as_slice::<f64>().unwrap())
        {
            assert!((g - w).abs() < 1e-12, "{g} vs {w}");
        }
    }
}

/// Several threads backpropagating through the same variants agree.
#[test]
fn concurrent_backward_over_one_variant_agrees() {
    let ctx = EagerRuntime::new().unwrap();
    let want = {
        let x = vec_f64(&ctx, &[0.2, 0.4, 0.6]);
        backward_of(&ctx, &x, |s, x| s.exp(x));
        grad_f64(&x)
    };
    std::thread::scope(|scope| {
        for _ in 0..8 {
            scope.spawn(|| {
                for _ in 0..50 {
                    let x = vec_f64(&ctx, &[0.2, 0.4, 0.6]);
                    backward_of(&ctx, &x, |s, x| s.exp(x));
                    assert_eq!(grad_f64(&x), want);
                }
            });
        }
    });
    // A snapshot taken before the first publish derives a variant itself (the
    // stale window of tenferro-rs#2826): at most once per backward in flight,
    // so at most 8 x 2 here, and never more once published.
    let derived = fragments(&ctx).misses;
    assert!((2..=16).contains(&derived), "derivations: {derived}");
    let x = vec_f64(&ctx, &[0.2, 0.4, 0.6]);
    backward_of(&ctx, &x, |s, x| s.exp(x));
    assert_eq!(
        fragments(&ctx).misses,
        derived,
        "published: nothing derived"
    );
}

/// An operation whose derivative embeds literal lengths (concatenate) has its
/// input shapes in the variant: other shapes are another variant, the same
/// shapes reuse the fragment, and the gradients are right in each case.
#[test]
fn a_length_embedding_derivative_is_keyed_by_shape() {
    let ctx = EagerRuntime::new().unwrap();
    let run = |left: usize, right: usize| {
        let a = vec_f64(&ctx, &vec![1.0; left]);
        let b = vec_f64(&ctx, &vec![2.0; right]);
        let weights: Vec<f64> = (0..left + right).map(|i| i as f64 + 1.0).collect();
        let w = ctx
            .constant_from(Tensor::from_vec_col_major(vec![left + right], weights.clone()).unwrap())
            .unwrap();
        let loss = ctx
            .with_eager_session(&mut CpuEngine::serial(), |s| {
                let cat = s.concatenate(&[&a, &b], 0)?;
                let weighted = s.mul(&cat, &w)?;
                s.reduce_sum(&weighted, None)
            })
            .unwrap();
        ctx.with_eager_session(&mut CpuEngine::serial(), |s| s.backward(&loss))
            .unwrap();
        assert_eq!(grad_f64(&a), weights[..left].to_vec());
        assert_eq!(grad_f64(&b), weights[left..].to_vec());
    };
    run(2, 3);
    let first = fragments(&ctx).misses;
    run(2, 3);
    assert_eq!(
        fragments(&ctx).misses,
        first,
        "same shapes reuse the fragment"
    );
    run(3, 2);
    assert!(
        fragments(&ctx).misses > first,
        "other shapes are another variant, and do not reuse (2,3)'s fragment"
    );
    let second = fragments(&ctx).misses;
    run(3, 2);
    run(2, 3);
    assert_eq!(fragments(&ctx).misses, second);
}

/// The derivative of a broadcast reduces the axes it expanded from extent 1, so
/// an extent-1 axis is part of the variant: `[3,1]` and `[3,3]` are different
/// variants, and an explicit singleton-expanding `broadcast_in_dim` and an
/// implicit broadcasting `add` give the gradients of the whole-journal path.
#[test]
fn singleton_axes_split_variants_and_broadcast_gradients_match() {
    let ctx = EagerRuntime::new().unwrap();
    let matrix = |rows: usize, cols: usize| {
        ctx.variable_from(
            Tensor::from_vec_col_major(
                vec![rows, cols],
                (0..rows * cols)
                    .map(|i| 0.1 * i as f64 + 0.3)
                    .collect::<Vec<_>>(),
            )
            .unwrap(),
        )
        .unwrap()
    };
    let weights = ctx
        .constant_from(
            Tensor::from_vec_col_major(vec![3, 4], (1..=12).map(f64::from).collect::<Vec<_>>())
                .unwrap(),
        )
        .unwrap();

    // Explicit broadcast of a [3,1] operand to [3,4].
    let x = matrix(3, 1);
    let loss = ctx
        .with_eager_session(&mut CpuEngine::serial(), |s| {
            let wide = s.broadcast_in_dim(&x, &[3, 4], &[0, 1])?;
            let weighted = s.mul(&wide, &weights)?;
            s.reduce_sum(&weighted, None)
        })
        .unwrap();
    let want = ctx
        .with_eager_session(&mut CpuEngine::serial(), |s| s.grad(&loss, &x))
        .unwrap();
    ctx.with_eager_session(&mut CpuEngine::serial(), |s| s.backward(&loss))
        .unwrap();
    let got = x.grad().unwrap().unwrap();
    assert_eq!(
        got.as_slice::<f64>().unwrap(),
        want.value().unwrap().as_slice::<f64>().unwrap()
    );
    // rows of `weights` summed over the four columns
    assert_eq!(got.as_slice::<f64>().unwrap(), &[22.0, 26.0, 30.0]);

    // Implicit broadcasting add of [3,1] and [3,4].
    let y = matrix(3, 1);
    let loss = ctx
        .with_eager_session(&mut CpuEngine::serial(), |s| {
            let wide = matrix_ones(&ctx, 3, 4);
            let sum = s.add(&y, &wide)?;
            let weighted = s.mul(&sum, &weights)?;
            s.reduce_sum(&weighted, None)
        })
        .unwrap();
    ctx.with_eager_session(&mut CpuEngine::serial(), |s| s.backward(&loss))
        .unwrap();
    assert_eq!(grad_f64(&y), vec![22.0, 26.0, 30.0]);

    // [3,1] and [3,3] are different variants of the same op.
    let before = fragments(&ctx).misses;
    let unit = matrix(3, 1);
    backward_of(&ctx, &unit, |s, v| s.exp(v));
    let after_unit = fragments(&ctx).misses;
    let full = matrix(3, 3);
    backward_of(&ctx, &full, |s, v| s.exp(v));
    assert!(after_unit > before);
    assert!(
        fragments(&ctx).misses > after_unit,
        "exp on [3,3] must not reuse exp on [3,1]"
    );
}

fn matrix_ones(ctx: &std::sync::Arc<EagerRuntime>, rows: usize, cols: usize) -> EagerTensor {
    ctx.constant_from(
        Tensor::from_vec_col_major(vec![rows, cols], vec![1.0_f64; rows * cols]).unwrap(),
    )
    .unwrap()
}

/// A concatenate whose operands are promoted to a common dtype records the
/// promoted dtype on the exactified operand, so its gradient matches the
/// whole-journal path.
#[test]
fn concatenate_with_a_promoted_operand_matches_the_functional_gradient() {
    let ctx = EagerRuntime::new().unwrap();
    let a = vec_f32(&ctx, &[0.5, 1.5]);
    let b = vec_f64(&ctx, &[2.0, 3.0]);
    let weights = ctx
        .constant_from(Tensor::from_vec_col_major(vec![4], vec![1.0_f64, 2.0, 3.0, 4.0]).unwrap())
        .unwrap();
    let loss = ctx
        .with_eager_session(&mut CpuEngine::serial(), |s| {
            let ea = s.exp(&a)?;
            let cat = s.concatenate(&[&ea, &b], 0)?;
            let weighted = s.mul(&cat, &weights)?;
            s.reduce_sum(&weighted, None)
        })
        .unwrap();
    let want = ctx
        .with_eager_session(&mut CpuEngine::serial(), |s| {
            crate::Result::Ok((s.grad(&loss, &a)?, s.grad(&loss, &b)?))
        })
        .unwrap();
    ctx.with_eager_session(&mut CpuEngine::serial(), |s| s.backward(&loss))
        .unwrap();
    let ga = a.grad().unwrap().unwrap();
    let gb = b.grad().unwrap().unwrap();
    assert_eq!(
        ga.as_slice::<f32>().unwrap(),
        want.0.value().unwrap().as_slice::<f32>().unwrap()
    );
    assert_eq!(
        gb.as_slice::<f64>().unwrap(),
        want.1.value().unwrap().as_slice::<f64>().unwrap()
    );
    assert_eq!(gb.as_slice::<f64>().unwrap(), &[3.0, 4.0]);
}

/// The harness's churn structure for call index `i`: 11 ops on a `[2, 2]` f32
/// leaf, bit `b` of `i` choosing `unary` (set) or `tanh` (clear). Returns the
/// number of non-finite forward values (every intermediate and the loss) plus
/// non-finite cotangent entries (tenferro-rs#2817).
fn churn_nonfinite_count(
    i: usize,
    unary: impl Fn(&mut crate::EagerSession<'_>, &EagerTensor) -> crate::Result<EagerTensor>,
) -> usize {
    let ctx = EagerRuntime::new().unwrap();
    let mut engine = CpuEngine::serial();
    let x = Tensor::from_vec_col_major(vec![2, 2], (0..4).map(|k| (k % 7) as f32 * 0.01).collect())
        .unwrap();
    let leaf = ctx.variable_from(x).unwrap();
    let mut bad = 0usize;
    let loss = ctx
        .with_eager_session(&mut engine, |s| {
            let mut v = leaf.clone();
            for b in 0..11 {
                v = if (i >> b) & 1 == 1 {
                    unary(s, &v)?
                } else {
                    s.tanh(&v)?
                };
                bad += v
                    .value()?
                    .as_slice::<f32>()?
                    .iter()
                    .filter(|x| !x.is_finite())
                    .count();
            }
            s.reduce_sum(&v, None)
        })
        .unwrap();
    ctx.with_eager_session(&mut engine, |s| s.backward(&loss))
        .unwrap();
    let grad = leaf.grad().unwrap().unwrap();
    bad + grad
        .as_slice::<f32>()
        .unwrap()
        .iter()
        .filter(|x| !x.is_finite())
        .count()
}

/// Permanent guard for the churn benchmark case: every one of the 2^11
/// structures (a superset of the call indices the harness uses) has finite
/// forward values and a finite gradient. A later op change that lets `Inf`
/// back in fails here, and the harness asserts the same on the indices it times.
#[test]
fn churn_case_is_finite_for_every_structure() {
    for i in 0..(1usize << 11) {
        let bad = churn_nonfinite_count(i, |s, v| s.sin(v));
        assert_eq!(bad, 0, "churn structure {i} has {bad} non-finite value(s)");
    }
}

/// The check has teeth: the retired exp/tanh churn op set trips it (44 of the
/// 400 timed cases had a non-finite gradient in #2816).
#[test]
fn churn_finiteness_check_detects_the_retired_exp_tanh_case() {
    let flagged = (1..=400usize)
        .filter(|&i| churn_nonfinite_count(i, |s, v| s.exp(v)) > 0)
        .count();
    assert!(
        flagged > 0,
        "exp/tanh churn should contain non-finite cases"
    );
}

/// What one backward costs in variant-table consults and mutex acquisitions
/// (tenferro-rs#2819, #2826). The snapshot design makes the table's cost a
/// per-backward one: no locked consult per node, one table lock per backward, one
/// prepared-memo lock per distinct (variant, signature) pair. `hits` still counts
/// one probe per node: that is the stated trade-off, not a defect.
#[test]
fn warm_backward_lookup_and_lock_counts() {
    use super::lock_counters::{self, PREPARED_MEMO, TABLE};
    let ctx = EagerRuntime::new().unwrap();
    let nodes_in_chain = 16_usize; // sin x16, then reduce_sum: 17 planned nodes
    let run = |x: &EagerTensor| {
        let loss = ctx
            .with_eager_session(&mut CpuEngine::serial(), |s| {
                let mut y = s.sin(x)?;
                for _ in 1..nodes_in_chain {
                    y = s.sin(&y)?;
                }
                s.reduce_sum(&y, None)
            })
            .unwrap();
        let stats0 = fragments(&ctx);
        let (t0, m0) = (
            lock_counters::read(&TABLE),
            lock_counters::read(&PREPARED_MEMO),
        );
        let l0 = ctx.variant_table.lookups();
        ctx.with_eager_session(&mut CpuEngine::serial(), |s| s.backward(&loss))
            .unwrap();
        let (t1, m1) = (
            lock_counters::read(&TABLE),
            lock_counters::read(&PREPARED_MEMO),
        );
        let l1 = ctx.variant_table.lookups();
        let stats1 = fragments(&ctx);
        (
            l1 - l0,
            t1 - t0,
            m1 - m0,
            stats1.hits - stats0.hits,
            stats1.misses - stats0.misses,
        )
    };
    let cold_x = vec_f64(&ctx, &[0.3, 0.5, 0.7]);
    let (_, cold_locks, _, cold_hits, cold_misses) = run(&cold_x);
    let nodes = (nodes_in_chain + 1) as u64;
    assert_eq!(cold_misses, 2, "cold: derivations = distinct variants");
    assert_eq!(cold_hits, nodes - 2, "every other probe is found");
    assert_eq!(cold_locks, 2, "cold: one snapshot lock and one publish");
    let warm_x = vec_f64(&ctx, &[0.3, 0.5, 0.7]);
    let (lookups, table_locks, memo_locks, hits, misses) = run(&warm_x);
    eprintln!(
        "#2826 warm backward over {nodes} nodes: locked_consults={lookups} table_locks={table_locks} prepared_memo_locks={memo_locks} hits={hits} misses={misses}"
    );
    assert_eq!(lookups, 0, "no locked consult on the hot path");
    assert_eq!(table_locks, 1, "one table lock per backward");
    assert_eq!(memo_locks, 2, "sin and reduce_sum: two distinct pairs");
    assert_eq!(hits, nodes, "hits still grows by one per node (trade-off)");
    assert_eq!(misses, 0);
}

/// The same counters for the forward walk.
#[test]
fn warm_jvp_lookup_and_lock_counts() {
    use super::lock_counters::{self, PREPARED_MEMO, TABLE};
    let ctx = EagerRuntime::new().unwrap();
    let run = || {
        let x = vec_f64(&ctx, &[0.3, 0.5, 0.7]);
        let tangent = ctx
            .constant_from(Tensor::from_vec_col_major(vec![3], vec![1.0_f64, 1.0, 1.0]).unwrap())
            .unwrap();
        let loss = ctx
            .with_eager_session(&mut CpuEngine::serial(), |s| {
                let mut y = s.sin(&x)?;
                for _ in 1..16 {
                    y = s.sin(&y)?;
                }
                s.reduce_sum(&y, None)
            })
            .unwrap();
        let _guard = ctx.no_grad();
        let stats0 = fragments(&ctx);
        let (t0, m0) = (
            lock_counters::read(&TABLE),
            lock_counters::read(&PREPARED_MEMO),
        );
        let l0 = ctx.variant_table.lookups();
        ctx.with_eager_session(&mut CpuEngine::serial(), |s| s.jvp(&loss, &x, &tangent))
            .unwrap();
        (
            ctx.variant_table.lookups() - l0,
            lock_counters::read(&TABLE) - t0,
            lock_counters::read(&PREPARED_MEMO) - m0,
            fragments(&ctx).hits - stats0.hits,
        )
    };
    run();
    // The chain's variants differ by activity mask (first, middle, last `sin`,
    // `reduce_sum`); each was derived once and has one signature.
    let variants = fragments(&ctx).misses;
    let (lookups, table_locks, memo_locks, hits) = run();
    assert_eq!(fragments(&ctx).misses, variants, "warm: nothing derived");
    assert_eq!(lookups, 0);
    assert_eq!(table_locks, 1);
    assert_eq!(memo_locks, variants, "one memo lock per distinct pair");
    assert!(variants < 17);
    assert_eq!(hits, 17, "hits still grows by one per node");
}

/// Eviction is FIFO and an evicted variant is derived again exactly once.
#[test]
fn an_evicted_variant_rederives_exactly_once() {
    let ctx = EagerRuntime::new().unwrap();
    ctx.variant_table.set_limit_for_test(1).unwrap();
    let x = vec_f64(&ctx, &[0.5, 0.6]);
    backward_of(&ctx, &x, |s, x| s.exp(x)); // derives exp, reduce_sum; keeps the newest
    let before = fragments(&ctx);
    assert_eq!((before.entries, before.evictions), (1, 1));
    let y = vec_f64(&ctx, &[0.5, 0.6]);
    backward_of(&ctx, &y, |s, x| s.exp(x));
    let after = fragments(&ctx);
    // The plan walks root-first, so `reduce_sum` was published first and is the
    // one FIFO evicted; `exp` (newest) is found, `reduce_sum` derived again once.
    assert_eq!(after.misses - before.misses, 1);
    assert_eq!(after.hits - before.hits, 1);
    assert_eq!(grad_f64(&x), grad_f64(&y));
}

/// Backwards over the same variants while another thread clears and forces
/// evictions still give the serial gradient.
#[test]
fn backward_is_sound_while_the_table_is_cleared_and_evicted() {
    let ctx = EagerRuntime::new().unwrap();
    let want = {
        let x = vec_f64(&ctx, &[0.2, 0.4, 0.6]);
        backward_of(&ctx, &x, |s, x| s.exp(x));
        grad_f64(&x)
    };
    let stop = std::sync::atomic::AtomicBool::new(false);
    std::thread::scope(|scope| {
        scope.spawn(|| {
            let mut round = 0_usize;
            while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                if round.is_multiple_of(2) {
                    ctx.clear_caches().unwrap();
                } else {
                    ctx.variant_table.set_limit_for_test(1 + round % 3).unwrap();
                }
                round += 1;
            }
        });
        let workers: Vec<_> = (0..2)
            .map(|_| {
                scope.spawn(|| {
                    for _ in 0..60 {
                        let x = vec_f64(&ctx, &[0.2, 0.4, 0.6]);
                        backward_of(&ctx, &x, |s, x| s.exp(x));
                        assert_eq!(grad_f64(&x), want);
                    }
                })
            })
            .collect();
        for worker in workers {
            worker.join().unwrap();
        }
        stop.store(true, std::sync::atomic::Ordering::Relaxed);
    });
}

/// Per-node cost of a warm backward (tenferro-rs#2826), reported not asserted:
/// `env -u RUSTFLAGS -u CARGO_ENCODED_RUSTFLAGS cargo test -p tenferro-ad --release --lib lookup_cost -- --ignored --nocapture`.
/// A 200-node `sin` chain plus `reduce_sum` (finite by construction). Rows:
/// 1 thread; 8 threads each running its own backward on ONE shared runtime
/// (case (b), what #2820 measured); 8 threads on 8 separate runtimes (control).
/// Uses only the public eager API, so the same function runs on a base checkout.
#[test]
#[ignore = "timing report"]
fn lookup_cost_report() {
    use std::time::{Duration, Instant};
    let chain = 200_usize;
    let nodes = chain as u32 + 1;
    let run = |ctx: &std::sync::Arc<EagerRuntime>, reps: usize| -> Duration {
        let mut total = Duration::ZERO;
        for _ in 0..reps {
            let x = vec_f64(ctx, &[0.3, 0.5, 0.7]);
            let loss = ctx
                .with_eager_session(&mut CpuEngine::serial(), |s| {
                    let mut y = s.sin(&x)?;
                    for _ in 1..chain {
                        y = s.sin(&y)?;
                    }
                    s.reduce_sum(&y, None)
                })
                .unwrap();
            let t = Instant::now();
            ctx.with_eager_session(&mut CpuEngine::serial(), |s| s.backward(&loss))
                .unwrap();
            total += t.elapsed();
            assert!(grad_f64(&x).iter().all(|g| g.is_finite()));
        }
        total / reps as u32 / nodes
    };
    for round in 0..3 {
        let ctx = EagerRuntime::new().unwrap();
        run(&ctx, 20);
        let one = run(&ctx, 300);
        eprintln!("round {round}: 1 thread: {one:?}/node");
        for (label, shared) in [
            ("8 threads, one shared runtime (b)", true),
            ("8 threads, 8 separate runtimes", false),
        ] {
            let shared_ctx = EagerRuntime::new().unwrap();
            run(&shared_ctx, 20);
            let per: Vec<Duration> = std::thread::scope(|scope| {
                let handles: Vec<_> = (0..8)
                    .map(|_| {
                        scope.spawn(|| {
                            let own;
                            let ctx = if shared {
                                &shared_ctx
                            } else {
                                own = EagerRuntime::new().unwrap();
                                run(&own, 20);
                                &own
                            };
                            run(ctx, 300)
                        })
                    })
                    .collect();
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });
            let mean = per.iter().sum::<Duration>() / 8;
            eprintln!("round {round}: {label}: {mean:?}/node");
        }
    }
}

/// tenferro-rs#2874 stages 2–3: after warm-up, no node of an `exp` chain's
/// backward takes the `Runtime::run_cached` envelope, every `exp` backward node
/// hits a pre-validated light kernel with zero fallbacks, and the per-op
/// capability-lookup and injectivity-validation counts during backward are 0.
#[test]
fn exp_chain_backward_takes_no_run_cached_envelope() {
    let ctx = EagerRuntime::new().unwrap();
    let run_backward = |n: usize, x: &EagerTensor| {
        let mut engine = CpuEngine::serial();
        let loss = ctx
            .with_eager_session(&mut engine, |s| {
                let mut y = s.exp(x)?;
                for _ in 1..n {
                    y = s.exp(&y)?;
                }
                s.reduce_sum(&y, None)
            })
            .unwrap();
        let (d0, f0, h0, lf0, cap0, inj0) = (
            tenferro_runtime::run_direct_count(),
            tenferro_runtime::run_direct_fallback_count(),
            tenferro_runtime::light_kernel_count(),
            tenferro_runtime::light_fallback_count(),
            tenferro_cpu::cpu_capability_lookup_count(),
            tenferro_cpu::cpu_injectivity_validation_count(),
        );
        ctx.with_eager_session(&mut engine, |s| s.backward(&loss))
            .unwrap();
        (
            tenferro_runtime::run_direct_count() - d0,
            tenferro_runtime::run_direct_fallback_count() - f0,
            tenferro_runtime::light_kernel_count() - h0,
            tenferro_runtime::light_fallback_count() - lf0,
            tenferro_cpu::cpu_capability_lookup_count() - cap0,
            tenferro_cpu::cpu_injectivity_validation_count() - inj0,
        )
    };
    let x = vec_f32(&ctx, &[0.01, 0.02, 0.03, 0.04]);
    let _ = run_backward(10, &x); // warm-up: derives, prepares, and builds light records
    let (d10, f10, h10, lf10, cap10, inj10) = run_backward(10, &x);
    let (d20, f20, h20, lf20, cap20, inj20) = run_backward(20, &x);
    assert_eq!(f10, 0, "per-node run_cached calls (N=10)");
    assert_eq!(f20, 0, "per-node run_cached calls (N=20)");
    assert!(d10 >= 10, "every exp node and the sum run direct (N=10)");
    assert!(d20 >= 20, "every exp node and the sum run direct (N=20)");
    assert_eq!(h10, 10, "exact light kernel hits on 10-node exp backward");
    assert_eq!(h20, 20, "exact light kernel hits on 20-node exp backward");
    assert_eq!(lf10, 0, "no light fallbacks (N=10)");
    assert_eq!(lf20, 0, "no light fallbacks (N=20)");
    assert_eq!(cap10, 0, "0 capability lookups on warm exp backward (N=10)");
    assert_eq!(cap20, 0, "0 capability lookups on warm exp backward (N=20)");
    assert_eq!(
        inj20 - inj10,
        0,
        "per-op injectivity validation passes on warm exp backward must be 0"
    );
}
