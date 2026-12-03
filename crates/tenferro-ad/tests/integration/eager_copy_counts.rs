//! tenferro-rs#2778: a tracked eager op reads its inputs in place.
//!
//! Copies are counted at their source (`duplicate_value_in_session`), not
//! through a global allocator.

use tenferro_ad::{eager_value_materialization_counts as counts, EagerRuntime, Tensor};
use tenferro_cpu::CpuEngine;
use tenferro_tensor::DotGeneralConfig;

fn var(ctx: &std::sync::Arc<EagerRuntime>, shape: &[usize], salt: f32) -> tenferro_ad::EagerTensor {
    let n: usize = shape.iter().product();
    let data = (0..n).map(|i| ((i % 17) as f32) * 0.05 + salt).collect();
    ctx.variable_from(Tensor::from_vec_col_major(shape.to_vec(), data).unwrap())
        .unwrap()
}

#[test]
fn a_tracked_add_materializes_no_inputs() {
    let ctx = EagerRuntime::new().unwrap();
    let (a, b) = (var(&ctx, &[64, 64], 0.1), var(&ctx, &[64, 64], 0.2));
    let before = counts();
    let sum = ctx
        .with_eager_session(&mut CpuEngine::serial(), |s| s.add(&a, &b))
        .unwrap();
    let after = counts();
    assert_eq!((after.0 - before.0, after.1 - before.1), (0, 0));
    assert_eq!(sum.shape(), &[64, 64]);
}

#[test]
fn a_tracked_dot_general_materializes_no_inputs() {
    let ctx = EagerRuntime::new().unwrap();
    let (a, b) = (var(&ctx, &[64, 32], 0.1), var(&ctx, &[32, 16], 0.3));
    let config = DotGeneralConfig {
        lhs_contracting_dims: [1usize].as_slice().into(),
        rhs_contracting_dims: [0usize].as_slice().into(),
        lhs_batch_dims: Default::default(),
        rhs_batch_dims: Default::default(),
    };
    let before = counts();
    let product = ctx
        .with_eager_session(&mut CpuEngine::serial(), |s| s.dot_general(&a, &b, config))
        .unwrap();
    let after = counts();
    assert_eq!((after.0 - before.0, after.1 - before.1), (0, 0));
    assert_eq!(product.shape(), &[64, 16]);
}

#[test]
fn gradients_of_tracked_ops_are_unchanged() {
    let ctx = EagerRuntime::new().unwrap();
    let (a, b) = (var(&ctx, &[8, 8], 0.1), var(&ctx, &[8, 8], 0.2));
    let loss = ctx
        .with_eager_session(&mut CpuEngine::serial(), |s| {
            let p = s.mul(&a, &b)?;
            let q = s.add(&p, &a)?;
            s.reduce_sum(&q, Some(&[0, 1]))
        })
        .unwrap();
    ctx.with_eager_session(&mut CpuEngine::serial(), |s| s.backward(&loss))
        .unwrap();
    // d/da sum(a*b + a) = b + 1, d/db = a
    let (ga, gb) = (a.grad().unwrap().unwrap(), b.grad().unwrap().unwrap());
    let (av, bv) = (
        a.value().unwrap().as_slice::<f32>().unwrap().to_vec(),
        b.value().unwrap().as_slice::<f32>().unwrap().to_vec(),
    );
    for i in 0..64 {
        assert_eq!(ga.as_slice::<f32>().unwrap()[i], bv[i] + 1.0);
        assert_eq!(gb.as_slice::<f32>().unwrap()[i], av[i]);
    }
}

/// tenferro-rs#2781: the first gradient of a leaf moves into its slot.
#[test]
fn the_first_backward_stores_gradients_without_copying_and_the_second_accumulates() {
    use tenferro_ad::eager_gradient_store_copy_counts as store_copies;
    let ctx = EagerRuntime::new().unwrap();
    let (x, w) = (var(&ctx, &[64, 64], 0.1), var(&ctx, &[64, 64], 0.2));
    let loss = ctx
        .with_eager_session(&mut CpuEngine::serial(), |s| {
            let p = s.mul(&x, &w)?;
            s.reduce_sum(&p, Some(&[0, 1]))
        })
        .unwrap();
    let before = store_copies();
    ctx.with_eager_session(&mut CpuEngine::serial(), |s| s.backward(&loss))
        .unwrap();
    let after = store_copies();
    assert_eq!(
        (after.0 - before.0, after.1 - before.1),
        (0, 0),
        "first backward"
    );
    let first: Vec<f32> = w
        .grad()
        .unwrap()
        .unwrap()
        .as_slice::<f32>()
        .unwrap()
        .to_vec();
    let xv: Vec<f32> = x.value().unwrap().as_slice::<f32>().unwrap().to_vec();
    assert_eq!(first, xv); // d/dw sum(x*w) = x

    ctx.with_eager_session(&mut CpuEngine::serial(), |s| s.backward(&loss))
        .unwrap();
    let second = w.grad().unwrap().unwrap();
    for (g, x) in second.as_slice::<f32>().unwrap().iter().zip(&xv) {
        assert_eq!(*g, *x + *x); // accumulated, not replaced
    }
}

/// tenferro-rs#2780: `backward` selects its targets from the journal walk, so
/// the number of slot lookups is the number of reachable leaves, not the number
/// of live tensors.
#[test]
fn backward_looks_up_only_the_reachable_leaves() {
    use tenferro_ad::eager_backward_slot_lookup_count as lookups;
    let ctx = EagerRuntime::new().unwrap();
    let unrelated: Vec<_> = (0..100).map(|i| var(&ctx, &[2], i as f32)).collect();
    let (x, w) = (var(&ctx, &[4], 0.1), var(&ctx, &[4], 0.2));
    let loss = ctx
        .with_eager_session(&mut CpuEngine::serial(), |s| {
            let p = s.mul(&x, &w)?;
            s.reduce_sum(&p, Some(&[0]))
        })
        .unwrap();
    let before = lookups();
    ctx.with_eager_session(&mut CpuEngine::serial(), |s| s.backward(&loss))
        .unwrap();
    assert_eq!(
        lookups() - before,
        2,
        "two reachable leaves, 100 unrelated tensors alive"
    );
    assert!(unrelated.iter().all(|u| u.grad().unwrap().is_none()));
    assert!(x.grad().unwrap().is_some() && w.grad().unwrap().is_some());
}
