use crate::{EagerRuntime, Tensor};

#[test]
fn backward_shares_one_fragment_per_node_and_separates_active_masks() {
    let ctx = EagerRuntime::new().unwrap();
    let leaf = |values| {
        ctx.variable_from(Tensor::from_vec_col_major(vec![2], values).unwrap())
            .unwrap()
    };
    let x = leaf(vec![2.0_f64, 3.0]);
    let y = leaf(vec![5.0_f64, 7.0]);
    let unused = leaf(vec![11.0_f64, 13.0]);
    let loss = ctx
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            let product = s.mul(&x, &y)?;
            s.reduce_sum(&product, Some(&[0]))
        })
        .unwrap();
    loss.runtime()
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            s.backward(&loss)
        })
        .unwrap();
    assert_eq!(
        x.grad().unwrap().unwrap().as_slice::<f64>().unwrap(),
        &[5.0, 7.0]
    );
    assert_eq!(
        y.grad().unwrap().unwrap().as_slice::<f64>().unwrap(),
        &[2.0, 3.0]
    );
    assert!(unused.grad().unwrap().is_none());
    // Backward uses one fragment per node variant (mul with both inputs
    // active, reduce_sum) and no whole-program prepared derivative.
    let stats = ctx.cache_stats().unwrap();
    assert_eq!(stats.variant_fragments.entries, 2);
    assert_eq!(stats.variant_fragments.misses, 2);
    assert_eq!(stats.prepared_derivatives.entries, 0);

    // A single-input VJP derives a separate single-active-input fragment for
    // `mul`, reuses `reduce_sum`, and never falls back to prepared_derivatives.
    let gx = ctx
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            s.grad(&loss, &x)
        })
        .unwrap();
    assert_eq!(gx.value().unwrap().as_slice::<f64>().unwrap(), &[5.0, 7.0]);
    let after_grad = ctx.cache_stats().unwrap();
    assert_eq!(after_grad.prepared_derivatives.entries, 0);
    assert_eq!(after_grad.variant_fragments.entries, 3);
    assert_eq!(after_grad.variant_fragments.hits, 1);
    let before = after_grad.variant_fragments;
    loss.runtime()
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            s.backward(&loss)
        })
        .unwrap();
    let after = ctx.cache_stats().unwrap().variant_fragments;
    assert_eq!(after.hits, before.hits + 2, "one hit per node variant");
    assert_eq!(after.misses, before.misses);
    assert_eq!(
        x.grad().unwrap().unwrap().as_slice::<f64>().unwrap(),
        &[10.0, 14.0]
    );
    assert_eq!(
        y.grad().unwrap().unwrap().as_slice::<f64>().unwrap(),
        &[4.0, 6.0]
    );
}
