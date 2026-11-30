//! Per-variant derived fragments for eager forward mode (tenferro-rs#2786).

use std::sync::Arc;

use crate::{EagerRuntime, EagerSession, EagerTensor, Tensor};
use tenferro_cpu::CpuEngine;

trait Build: Fn(&mut EagerSession<'_>, &EagerTensor) -> crate::Result<EagerTensor> {}
impl<F> Build for F where F: Fn(&mut EagerSession<'_>, &EagerTensor) -> crate::Result<EagerTensor> {}

fn leaf(ctx: &Arc<EagerRuntime>, shape: Vec<usize>, values: Vec<f64>) -> EagerTensor {
    ctx.variable_from(Tensor::from_vec_col_major(shape, values).unwrap())
        .unwrap()
}

fn constant(ctx: &Arc<EagerRuntime>, shape: Vec<usize>, values: Vec<f64>) -> EagerTensor {
    ctx.constant_from(Tensor::from_vec_col_major(shape, values).unwrap())
        .unwrap()
}

fn fragments(ctx: &Arc<EagerRuntime>) -> tenferro_tensor::CacheStats {
    ctx.cache_stats().unwrap().variant_fragments
}

fn values(t: &EagerTensor) -> Vec<f64> {
    t.value().unwrap().as_slice::<f64>().unwrap().to_vec()
}

/// Forward-mode derivative of `sum(f(x))` along `tangent`, without grad
/// recording (the per-variant path).
fn jvp_no_grad(
    ctx: &Arc<EagerRuntime>,
    x: &EagerTensor,
    tangent: &EagerTensor,
    f: &dyn Build,
) -> Vec<f64> {
    let loss = ctx
        .with_eager_session(&mut CpuEngine::serial(), |s| {
            let y = f(s, x)?;
            s.reduce_sum(&y, None)
        })
        .unwrap();
    let _guard = ctx.no_grad();
    let dy = ctx
        .with_eager_session(&mut CpuEngine::serial(), |s| s.jvp(&loss, x, tangent))
        .unwrap();
    assert!(!dy.tracks_grad());
    values(&dy)
}

/// The same derivative through the whole-journal path (grad recording on).
fn jvp_recorded(
    ctx: &Arc<EagerRuntime>,
    x: &EagerTensor,
    tangent: &EagerTensor,
    f: &dyn Build,
) -> Vec<f64> {
    let loss = ctx
        .with_eager_session(&mut CpuEngine::serial(), |s| {
            let y = f(s, x)?;
            s.reduce_sum(&y, None)
        })
        .unwrap();
    let dy = ctx
        .with_eager_session(&mut CpuEngine::serial(), |s| s.jvp(&loss, x, tangent))
        .unwrap();
    assert!(dy.tracks_grad());
    values(&dy)
}

/// Two graphs that differ in exactly one node's variant each hit their own
/// fragment; neither reuses the other's, and the reverse-mode fragment of the
/// same operation is a different variant from the forward-mode one.
#[test]
fn jvp_graphs_differing_in_one_variant_never_share_a_fragment() {
    let ctx = EagerRuntime::new().unwrap();
    let xs = vec![0.3_f64, -0.5, 0.8];
    let t = constant(&ctx, vec![3], vec![1.0; 3]);

    // Graph A: sum(exp(x)).
    let a = leaf(&ctx, vec![3], xs.clone());
    let da = jvp_no_grad(&ctx, &a, &t, &|s, x| s.exp(x));
    let after_a = fragments(&ctx);
    assert_eq!(after_a.misses, 2, "exp and reduce_sum derived once each");
    assert_eq!(after_a.entries, 2);
    assert!((da[0] - xs.iter().map(|x| x.exp()).sum::<f64>()).abs() < 1e-12);

    // Graph B differs only in the unary node.
    let b = leaf(&ctx, vec![3], xs.clone());
    let db = jvp_no_grad(&ctx, &b, &t, &|s, x| s.tanh(x));
    let after_b = fragments(&ctx);
    assert_eq!(after_b.misses, after_a.misses + 1, "only tanh is new");
    assert_eq!(after_b.hits, after_a.hits + 1, "reduce_sum is shared");
    let want: f64 = xs.iter().map(|x| 1.0 - x.tanh() * x.tanh()).sum();
    assert!((db[0] - want).abs() < 1e-12, "tanh tangent, not exp's");

    // Re-running either hits only its own fragment.
    let c = leaf(&ctx, vec![3], xs.clone());
    let d = leaf(&ctx, vec![3], xs.clone());
    assert_eq!(jvp_no_grad(&ctx, &c, &t, &|s, x| s.exp(x)), da);
    assert_eq!(jvp_no_grad(&ctx, &d, &t, &|s, x| s.tanh(x)), db);
    assert_eq!(fragments(&ctx).misses, after_b.misses);

    // Reverse mode of the same graph shares nothing with forward mode: one
    // table, two directions, each variant derived for its own direction.
    let e = leaf(&ctx, vec![3], xs);
    let loss = ctx
        .with_eager_session(&mut CpuEngine::serial(), |s| {
            let y = s.exp(&e)?;
            s.reduce_sum(&y, None)
        })
        .unwrap();
    ctx.with_eager_session(&mut CpuEngine::serial(), |s| s.backward(&loss))
        .unwrap();
    assert_eq!(
        fragments(&ctx).misses,
        after_b.misses + 2,
        "exp and reduce_sum VJPs are new next to their JVPs"
    );
}

/// dtype, rank and activity each split a forward-mode variant.
#[test]
fn jvp_dtype_rank_and_activity_are_part_of_the_variant() {
    let ctx = EagerRuntime::new().unwrap();
    let t = constant(&ctx, vec![2], vec![1.0; 2]);
    let x = leaf(&ctx, vec![2], vec![0.1, 0.2]);
    jvp_no_grad(&ctx, &x, &t, &|s, v| s.exp(v));
    let base = fragments(&ctx).misses;

    // Other rank: new exp and reduce_sum variants.
    let m = leaf(&ctx, vec![2, 2], vec![0.1; 4]);
    let tm = constant(&ctx, vec![2, 2], vec![1.0; 4]);
    jvp_no_grad(&ctx, &m, &tm, &|s, v| s.exp(v));
    assert_eq!(fragments(&ctx).misses, base + 2);

    // Activity: x is active in `add(x, c)` and inactive in `add(c, c)`-like
    // positions; a constant operand gives a different active-input mask.
    let c = constant(&ctx, vec![2], vec![0.5; 2]);
    let before = fragments(&ctx).misses;
    jvp_no_grad(&ctx, &x, &t, &|s, v| s.add(v, &c));
    let after_first = fragments(&ctx).misses;
    assert!(after_first > before, "add(x, c) is a new variant");
    jvp_no_grad(&ctx, &x, &t, &|s, v| s.add(&c, v));
    assert!(
        fragments(&ctx).misses > after_first,
        "add(c, x) has the other active-input mask"
    );
    let steady = fragments(&ctx).misses;
    jvp_no_grad(&ctx, &x, &t, &|s, v| s.add(v, &c));
    jvp_no_grad(&ctx, &x, &t, &|s, v| s.add(&c, v));
    assert_eq!(fragments(&ctx).misses, steady, "each rerun hits its own");
}

/// Parity: the per-variant forward walk equals the whole-journal path on a
/// graph mixing elementwise, broadcast, reduction and matmul nodes.
#[test]
fn jvp_per_variant_matches_the_whole_journal_path() {
    let ctx = EagerRuntime::new().unwrap();
    let w = constant(&ctx, vec![3, 2], vec![0.5, -0.2, 0.1, 0.7, -0.4, 0.3]);
    let bias = constant(&ctx, vec![1, 2], vec![0.1, -0.1]);
    let builds: Vec<(&str, Box<dyn Build>)> = vec![
        (
            "unary chain",
            Box::new(|s, x| {
                let a = s.sin(x)?;
                let b = s.mul(&a, x)?;
                s.tanh(&b)
            }),
        ),
        ("matmul + extent-1 broadcast", {
            let (w, bias) = (w.clone(), bias.clone());
            Box::new(move |s, x| {
                let h = s.matmul(x, &w)?;
                let bb = s.broadcast_in_dim(&bias, &[2, 2], &[0, 1])?;
                let z = s.add(&h, &bb)?;
                s.tanh(&z)
            })
        }),
        (
            "reshape + transpose",
            Box::new(|s, x| {
                let r = s.reshape(x, [3, 2])?;
                let t = s.transpose(&r, &[1, 0])?;
                s.exp(&t)
            }),
        ),
        (
            "concatenate",
            Box::new(|s, x| {
                let c = s.concatenate(&[x, x], 0)?;
                s.sin(&c)
            }),
        ),
    ];
    for (name, build) in builds {
        let (shape, vals) = if name.starts_with("matmul") {
            (vec![2, 3], vec![0.1, 0.2, 0.3, -0.4, 0.5, 0.6])
        } else {
            (vec![6], vec![0.1, 0.2, 0.3, -0.4, 0.5, 0.6])
        };
        let shape = if name.starts_with("reshape") {
            vec![6]
        } else {
            shape
        };
        let x = leaf(&ctx, shape.clone(), vals.clone());
        let t = constant(&ctx, shape, vals.iter().map(|v| v + 1.0).collect());
        let fast = jvp_no_grad(&ctx, &x, &t, &*build);
        let slow = jvp_recorded(&ctx, &x, &t, &*build);
        assert_eq!(fast.len(), slow.len(), "{name}");
        for (f, s) in fast.iter().zip(&slow) {
            assert!((f - s).abs() < 1e-12, "{name}: {fast:?} vs {slow:?}");
        }
    }
}

/// After warm-up a forward-mode derivative of a known structure derives
/// nothing, replays nothing and runs no AD transform, and a dropped
/// intermediate handle does not matter.
#[test]
fn jvp_after_warmup_derives_replays_and_transforms_nothing() {
    let ctx = EagerRuntime::new().unwrap();
    let t = constant(&ctx, vec![2], vec![1.0, 1.0]);
    let run = |ctx: &Arc<EagerRuntime>| {
        let x = leaf(ctx, vec![2], vec![0.3, 0.4]);
        let y = constant(ctx, vec![2], vec![0.1, 0.2]);
        let loss = ctx
            .with_eager_session(&mut CpuEngine::serial(), |s| {
                let sum = s.add(&x, &y)?;
                let e = s.exp(&sum)?;
                drop(sum); // the handle of the intermediate is gone
                s.reduce_sum(&e, None)
            })
            .unwrap();
        let _guard = ctx.no_grad();
        let dy = ctx
            .with_eager_session(&mut CpuEngine::serial(), |s| s.jvp(&loss, &x, &t))
            .unwrap();
        values(&dy)
    };
    let first = run(&ctx);
    let want = (0.4_f64).exp() + (0.6_f64).exp();
    assert!((first[0] - want).abs() < 1e-12);
    let misses = fragments(&ctx).misses;
    let transforms = ctx.cache_stats().unwrap().ad_transforms;
    let replays = ctx.semantic_replay_count();
    for _ in 0..5 {
        assert_eq!(run(&ctx), first);
    }
    assert_eq!(fragments(&ctx).misses, misses, "no derivation");
    assert_eq!(ctx.semantic_replay_count(), replays, "no replay");
    let after = ctx.cache_stats().unwrap().ad_transforms;
    assert_eq!(after.misses, transforms.misses, "no AD transform");
    assert_eq!(after.entries, transforms.entries);
}

/// clear_caches clears forward-mode fragments with the backward ones: one table.
#[test]
fn jvp_fragments_live_in_the_shared_table_and_clear_with_it() {
    let ctx = EagerRuntime::new().unwrap();
    let t = constant(&ctx, vec![2], vec![1.0; 2]);
    let x = leaf(&ctx, vec![2], vec![0.1, 0.2]);
    jvp_no_grad(&ctx, &x, &t, &|s, v| s.exp(v));
    assert_eq!(fragments(&ctx).entries, 2);
    ctx.clear_caches().unwrap();
    assert_eq!(fragments(&ctx).entries, 0);
    jvp_no_grad(&ctx, &x, &t, &|s, v| s.exp(v));
    assert_eq!(fragments(&ctx).misses, 2, "re-derived once after clear");
}

/// The harness's JVP churn structure for call index `i` (see
/// `docs/benchmarks/d3raw/d3_ad.rs.txt`): 11 ops on a `[2, 2]` f32 leaf, bit `b`
/// choosing `unary` (set) or `tanh` (clear). Returns the count of non-finite
/// forward values and non-finite tangent entries.
fn jvp_churn_nonfinite_count(
    i: usize,
    unary: impl Fn(&mut EagerSession<'_>, &EagerTensor) -> crate::Result<EagerTensor>,
) -> usize {
    let ctx = EagerRuntime::new().unwrap();
    let mut engine = CpuEngine::serial();
    let x = Tensor::from_vec_col_major(vec![2, 2], (0..4).map(|k| (k % 7) as f32 * 0.01).collect())
        .unwrap();
    let leaf = ctx.variable_from(x).unwrap();
    let tangent = ctx
        .constant_from(Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f32; 4]).unwrap())
        .unwrap();
    let mut bad = 0usize;
    let out = ctx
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
            Ok::<_, crate::Error>(v)
        })
        .unwrap();
    let _guard = ctx.no_grad();
    let dy = ctx
        .with_eager_session(&mut engine, |s| s.jvp(&out, &leaf, &tangent))
        .unwrap();
    bad + dy
        .value()
        .unwrap()
        .as_slice::<f32>()
        .unwrap()
        .iter()
        .filter(|x| !x.is_finite())
        .count()
}

/// Permanent guard for the JVP churn case (the pattern of #2817): every one of
/// the 2^11 structures has finite forward values and a finite tangent.
#[test]
fn jvp_churn_case_is_finite_for_every_structure() {
    for i in 0..(1usize << 11) {
        let bad = jvp_churn_nonfinite_count(i, |s, v| s.sin(v));
        assert_eq!(
            bad, 0,
            "JVP churn structure {i} has {bad} non-finite value(s)"
        );
    }
}

/// The check has teeth: an exp/tanh op set trips it.
#[test]
fn jvp_churn_finiteness_check_detects_the_exp_tanh_case() {
    let flagged = (1..=400usize)
        .filter(|&i| jvp_churn_nonfinite_count(i, |s, v| s.exp(v)) > 0)
        .count();
    assert!(
        flagged > 0,
        "exp/tanh JVP churn should contain non-finite cases"
    );
}
