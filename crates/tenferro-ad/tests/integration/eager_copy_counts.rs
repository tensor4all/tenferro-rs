//! tenferro-rs#2778, #2779: eager paths that must not copy a retained value.
//!
//! Copies are counted at their source, one counter per copy helper
//! (`to_contiguous_read`, `duplicate_value_in_session`, `cpu_host_owned_read`),
//! and always as calls and bytes rather than as global allocations.

use tenferro_ad::{
    eager_materialization_counts as counts, EagerMaterializationCounts, EagerRuntime, Tensor,
};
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
    assert_eq!(counts().since(before), EagerMaterializationCounts::zero());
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
    assert_eq!(counts().since(before), EagerMaterializationCounts::zero());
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

fn var64(ctx: &std::sync::Arc<EagerRuntime>) -> tenferro_ad::EagerTensor {
    let data: Vec<f32> = (0..64 * 64).map(|i| (i % 13) as f32 * 0.25).collect();
    ctx.variable_from(Tensor::from_vec_col_major(vec![64, 64], data).unwrap())
        .unwrap()
}

/// tenferro-rs#2779 items 1 and 3: a leaf and an untracked input of a tracked op
/// are retained by sharing the container, not by copying the payload.
#[test]
fn leaves_and_untracked_inputs_are_retained_without_materializing() {
    let ctx = EagerRuntime::new().unwrap();
    let data = || -> Vec<f32> { (0..64 * 64).map(|i| (i % 11) as f32 * 0.5).collect() };

    let before = counts();
    let x = ctx
        .variable_from(Tensor::from_vec_col_major(vec![64, 64], data()).unwrap())
        .unwrap();
    let c = ctx
        .constant_from(Tensor::from_vec_col_major(vec![64, 64], data()).unwrap())
        .unwrap();
    assert_eq!(
        counts().since(before),
        EagerMaterializationCounts::zero(),
        "variable_from and constant_from copy nothing"
    );

    // A tracked op whose second input carries no semantic value: the constant
    // leaf shares that input's container instead of duplicating it.
    let untracked = ctx
        .constant_from(Tensor::from_vec_col_major(vec![64, 64], data()).unwrap())
        .unwrap();
    let before = counts();
    let product = ctx
        .with_eager_session(&mut CpuEngine::serial(), |s| s.mul(&x, &untracked))
        .unwrap();
    assert_eq!(
        counts().since(before),
        EagerMaterializationCounts::zero(),
        "the untracked input of a tracked op is retained, not duplicated"
    );
    assert_eq!(product.shape(), &[64, 64]);
    let _ = c;
}

/// tenferro-rs#2779 item 2: the structural ops build a new layout over the same
/// retained container and copy no elements.
#[test]
fn structural_ops_share_the_retained_container() {
    let ctx = EagerRuntime::new().unwrap();
    let x = var64(&ctx);
    let before = counts();
    let (transposed, reshaped, sliced, broadcast) = ctx
        .with_eager_session(&mut CpuEngine::serial(), |s| {
            let transposed = s.transpose(&x, &[1, 0])?;
            let reshaped = s.reshape(&x, [4096])?;
            let sliced = s.slice(
                &transposed,
                tenferro_tensor::SliceConfig {
                    starts: vec![0, 0],
                    limits: vec![64, 32],
                    strides: vec![1, 1],
                },
            )?;
            let broadcast = s.broadcast_in_dim(&x, &[3, 64, 64], &[1, 2])?;
            Ok::<_, tenferro_ad::Error>((transposed, reshaped, sliced, broadcast))
        })
        .unwrap();
    assert_eq!(
        counts().since(before),
        EagerMaterializationCounts::zero(),
        "transpose/reshape/slice/broadcast_in_dim copy nothing"
    );
    assert_eq!(transposed.shape(), &[64, 64]);
    assert_eq!(reshaped.shape(), &[4096]);
    assert_eq!(sliced.shape(), &[64, 32]);
    assert_eq!(broadcast.shape(), &[3, 64, 64]);

    // The shared layouts still read the original elements in the right order.
    // Reading a structural handle's compact values is the explicit
    // materialization boundary, so it is taken after the count assertion.
    let (xv, transposed_values, reshaped_values, sliced_shape) = ctx
        .with_eager_session(&mut CpuEngine::serial(), |s| {
            let mut read = |t: &tenferro_ad::EagerTensor| -> Result<Vec<f32>, tenferro_ad::Error> {
                Ok(s.duplicate_value(t)?.as_slice::<f32>()?.to_vec())
            };
            let xv = read(&x)?;
            let transposed_values = read(&transposed)?;
            let reshaped_values = read(&reshaped)?;
            let sliced_shape = s.duplicate_value(&sliced)?.shape().to_vec();
            Ok::<_, tenferro_ad::Error>((xv, transposed_values, reshaped_values, sliced_shape))
        })
        .unwrap();
    // Column-major `T[i + 64*j] == x[j + 64*i]`.
    assert_eq!(transposed_values[..4], [xv[0], xv[64], xv[128], xv[192]]);
    assert_eq!(reshaped_values, xv);
    assert_eq!(sliced_shape, vec![64, 32]);
}

/// tenferro-rs#2779 (behaviour change): a strided view is refused, a compact
/// slice of a uniquely held root extracts with its layout, a shared root is not
/// stolen, and an owner-layout handle still extracts.
#[test]
fn into_value_refuses_a_structural_view_and_still_extracts_an_owner() {
    use tenferro_ad::IntoValueError;
    use tenferro_tensor::SliceConfig;

    let ctx = EagerRuntime::new().unwrap();

    // A strided view (transpose) is refused with the unchanged handle.
    let untracked = ctx
        .constant_from(Tensor::from_vec_col_major(vec![64, 64], vec![0.5f32; 4096]).unwrap())
        .unwrap();
    let structural = ctx
        .with_eager_session(&mut CpuEngine::serial(), |s| {
            s.transpose(&untracked, &[1, 0])
        })
        .unwrap();
    match structural.into_value() {
        Err(IntoValueError::Extract { error, value }) => {
            assert!(
                matches!(
                    error,
                    tenferro_tensor::GroupError::NonCompactDescriptor { .. }
                ),
                "a transposed layout is not its owner's compact layout: {error:?}"
            );
            assert_eq!(value.shape(), &[64, 64]);
        }
        Err(IntoValueError::NotUnique(_)) => {
            panic!("an untracked structural handle is unique, only its layout is a view")
        }
        Ok(_) => panic!("a transposed value must not extract its owner uncompact"),
    }

    // A strided slice is refused too, even when its root is uniquely held.
    let root = ctx
        .constant_from(Tensor::from_vec_col_major(vec![4], vec![1.0f32, 2.0, 3.0, 4.0]).unwrap())
        .unwrap();
    let strided = ctx
        .with_eager_session(&mut CpuEngine::serial(), |s| {
            s.slice(
                &root,
                SliceConfig {
                    starts: vec![0],
                    limits: vec![4],
                    strides: vec![2],
                },
            )
        })
        .unwrap();
    drop(root);
    assert!(matches!(
        strided.into_value(),
        Err(IntoValueError::Extract {
            error: tenferro_tensor::GroupError::NonCompactDescriptor { .. },
            ..
        })
    ));

    // A compact slice of a uniquely held root extracts the sliced values.
    let root = ctx
        .constant_from(Tensor::from_vec_col_major(vec![4], vec![1.0f32, 2.0, 3.0, 4.0]).unwrap())
        .unwrap();
    let config = || SliceConfig {
        starts: vec![1],
        limits: vec![3],
        strides: vec![1],
    };
    let shared_slice = ctx
        .with_eager_session(&mut CpuEngine::serial(), |s| s.slice(&root, config()))
        .unwrap();
    // While `root` is alive the container is shared: the slice is returned
    // unchanged as `NotUnique` instead of stealing the root.
    let shared_slice = match shared_slice.into_value() {
        Err(IntoValueError::NotUnique(handle)) => handle,
        other => panic!(
            "a slice of a shared root must be NotUnique: {:?}",
            other.is_ok()
        ),
    };
    drop(root);
    let extracted = shared_slice
        .into_value()
        .expect("a compact slice of a uniquely held root extracts");
    assert_eq!(extracted.shape(), &[2]);
    assert_eq!(extracted.as_slice::<f32>().unwrap(), &[2.0, 3.0]);

    // An owner-layout handle with no live graph still extracts without a copy.
    let owner = ctx
        .constant_from(Tensor::from_vec_col_major(vec![2], vec![1.0f32, 2.0]).unwrap())
        .unwrap();
    let extracted = owner.into_value().expect("unique owner layout extracts");
    assert_eq!(extracted.as_slice::<f32>().unwrap(), &[1.0, 2.0]);
}

fn constant(
    ctx: &std::sync::Arc<EagerRuntime>,
    shape: &[usize],
    salt: f32,
) -> tenferro_ad::EagerTensor {
    let n: usize = shape.iter().product();
    let data = (0..n).map(|i| ((i % 13) as f32) * 0.03 + salt).collect();
    ctx.constant_from(Tensor::from_vec_col_major(shape.to_vec(), data).unwrap())
        .unwrap()
}

/// tenferro-rs#2774: `backward` binds the seed, the leaves and the saved
/// residuals to the derivative programs as borrowed reads. `exp` saves its
/// output, so the walk reads a residual, two leaves and the seed.
#[test]
fn backward_binds_seed_leaves_and_residuals_without_copying() {
    let ctx = EagerRuntime::new().unwrap();
    let (x, w) = (var(&ctx, &[32, 16], 0.1), var(&ctx, &[32, 16], 0.2));
    let loss = ctx
        .with_eager_session(&mut CpuEngine::serial(), |s| {
            let e = s.exp(&x)?;
            let p = s.mul(&e, &w)?;
            s.reduce_sum(&p, None)
        })
        .unwrap();
    let before = counts();
    ctx.with_eager_session(&mut CpuEngine::serial(), |s| s.backward(&loss))
        .unwrap();
    // Before #2774: one copy of the output to shape the unit seed, and an
    // uncounted engine copy of the seed itself.
    assert_eq!(counts().since(before), EagerMaterializationCounts::zero());
    let (gx, gw) = (x.grad().unwrap().unwrap(), w.grad().unwrap().unwrap());
    let (xv, wv) = (x.value().unwrap(), w.value().unwrap());
    let (xv, wv) = (xv.as_slice::<f32>().unwrap(), wv.as_slice::<f32>().unwrap());
    for i in 0..xv.len() {
        // d/dx sum(exp(x) w) = exp(x) w, d/dw = exp(x)
        assert_close(gx.as_slice::<f32>().unwrap()[i], xv[i].exp() * wv[i]);
        assert_close(gw.as_slice::<f32>().unwrap()[i], xv[i].exp());
    }

    // A caller-given compact host cotangent is borrowed too.
    let y = ctx
        .with_eager_session(&mut CpuEngine::serial(), |s| {
            let e = s.exp(&x)?;
            s.mul(&e, &w)
        })
        .unwrap();
    let seed = constant(&ctx, &[32, 16], 0.5);
    let before = counts();
    ctx.with_eager_session(&mut CpuEngine::serial(), |s| s.backward_with(&y, &seed))
        .unwrap();
    // Before #2774: one 2048-byte copy of the cotangent.
    assert_eq!(counts().since(before), EagerMaterializationCounts::zero());
}

/// tenferro-rs#2774: the whole-journal path (the functional `grad`) binds
/// leaves and residuals as borrowed reads; it keeps one copy of the seed,
/// which the derivative result's record retains.
#[test]
fn whole_journal_grad_binds_leaves_and_residuals_without_copying() {
    let ctx = EagerRuntime::new().unwrap();
    let (x, w) = (var(&ctx, &[32, 16], 0.1), var(&ctx, &[32, 16], 0.2));
    let loss = ctx
        .with_eager_session(&mut CpuEngine::serial(), |s| {
            let e = s.exp(&x)?;
            let p = s.mul(&e, &w)?;
            s.reduce_sum(&p, None)
        })
        .unwrap();
    let before = counts();
    let g = ctx
        .with_eager_session(&mut CpuEngine::serial(), |s| s.grad(&loss, &x))
        .unwrap();
    // Before #2774: four contiguous copies (both leaves, the `exp` residual
    // and the seed, 6148 bytes) and two duplicates of the 4-byte seed.
    // After #3235: recorded per-variant `grad` borrows leaves, residuals and
    // the engine-ready seed without copying.
    let copies = counts().since(before);
    assert_eq!(copies, EagerMaterializationCounts::zero());
    let (gx, xv, wv) = (g.value().unwrap(), x.value().unwrap(), w.value().unwrap());
    let (xv, wv) = (xv.as_slice::<f32>().unwrap(), wv.as_slice::<f32>().unwrap());
    for (i, g) in gx.as_slice::<f32>().unwrap().iter().enumerate() {
        assert_close(*g, xv[i].exp() * wv[i]);
    }
}

fn assert_close(got: f32, want: f32) {
    assert!(
        (got - want).abs() <= 1e-5 * want.abs().max(1.0),
        "{got} vs {want}"
    );
}

/// tenferro-rs#2774's MLP shape: `backward` copies nothing, and the
/// whole-journal `grad` copies only its 4-byte seed (leaves, the 401 KB `x`
/// among them, are borrowed).
#[test]
fn mlp_backward_copies_no_leaf_seed_or_residual() {
    let ctx = EagerRuntime::new().unwrap();
    let x = constant(&ctx, &[128, 784], 0.1);
    let w1 = var(&ctx, &[784, 128], 0.1);
    let w2 = var(&ctx, &[128, 64], 0.1);
    let w3 = var(&ctx, &[64, 10], 0.1);
    let loss = ctx
        .with_eager_session(&mut CpuEngine::serial(), |s| {
            let h1 = s.matmul(&x, &w1)?;
            let h2 = s.matmul(&h1, &w2)?;
            let h = s.matmul(&h2, &w3)?;
            s.reduce_sum(&h, None)
        })
        .unwrap();
    let before = counts();
    ctx.with_eager_session(&mut CpuEngine::serial(), |s| s.backward(&loss))
        .unwrap();
    assert_eq!(counts().since(before), EagerMaterializationCounts::zero());
    let before = counts();
    ctx.with_eager_session(&mut CpuEngine::serial(), |s| s.grad(&loss, &w1))
        .unwrap();
    let copies = counts().since(before);
    assert_eq!(copies, EagerMaterializationCounts::zero(), "{copies:?}");
}

/// `jvp_by_variants` borrows an engine-ready tangent seed without copying,
/// reuses pooled buffers for pass-through tangent copies (e.g. `add(sq, c)`),
/// and preserves bit-for-bit results on both compact and strided-view seeds.
#[test]
fn jvp_by_variants_borrows_seed_and_reuses_pool_buffers() {
    let ctx = EagerRuntime::new().unwrap();
    let mut engine = CpuEngine::serial();
    let x = var(&ctx, &[16, 16], 0.1);
    let c = constant(&ctx, &[16, 16], 0.2);
    let tan = constant(&ctx, &[16, 16], 0.3);

    let loss = ctx
        .with_eager_session(&mut engine, |s| {
            let sq = s.mul(&x, &x)?;
            let z = s.add(&sq, &c)?;
            let ex = s.exp(&z)?;
            let th = s.tanh(&ex)?;
            s.reduce_sum(&th, None)
        })
        .unwrap();

    // Warm up the variant table and buffer pool; even the cold call borrows the
    // compact host tangent seed without an eager materialization copy.
    let first_bits = {
        let _guard = ctx.no_grad();
        let before = counts();
        let dy = ctx
            .with_eager_session(&mut engine, |s| s.jvp(&loss, &x, &tan))
            .unwrap();
        assert_eq!(counts().since(before), EagerMaterializationCounts::zero());
        dy.value().unwrap().as_slice::<f32>().unwrap()[0].to_bits()
    };

    // Warm call: zero eager materialization copies, retained pool buffers stay
    // bounded (the pass-through `add` tangent copy checks out and returns to
    // the pool), and result is bit-for-bit identical.
    let pool_after_warm = engine.buffer_pool_stats();
    assert!(
        pool_after_warm.buffers > 0,
        "warm jvp_by_variants must retain recycled buffers in the CPU pool"
    );
    let second_bits = {
        let _guard = ctx.no_grad();
        let before = counts();
        let dy = ctx
            .with_eager_session(&mut engine, |s| s.jvp(&loss, &x, &tan))
            .unwrap();
        assert_eq!(counts().since(before), EagerMaterializationCounts::zero());
        dy.value().unwrap().as_slice::<f32>().unwrap()[0].to_bits()
    };
    assert_eq!(second_bits, first_bits);
    assert_eq!(
        engine.buffer_pool_stats(),
        pool_after_warm,
        "warm jvp_by_variants must reuse the pool without growing retained capacity"
    );

    // Non-compact (transposed) tangent seed falls back to materializing the
    // seed and produces the exact same bits as a compact seed with those values.
    let tan_t = ctx
        .with_eager_session(&mut engine, |s| s.transpose(&tan, &[1, 0]))
        .unwrap();
    let tan_t_compact = ctx
        .constant_from(
            ctx.with_eager_session(&mut engine, |s| s.duplicate_value(&tan_t))
                .unwrap(),
        )
        .unwrap();
    let (strided_bits, compact_bits) = {
        let _guard = ctx.no_grad();
        let before = counts();
        let dy_strided = ctx
            .with_eager_session(&mut engine, |s| s.jvp(&loss, &x, &tan_t))
            .unwrap();
        assert_eq!(
            counts().since(before).to_contiguous_read.0,
            1,
            "strided tangent seed falls back to materializing once"
        );
        let before_compact = counts();
        let dy_compact = ctx
            .with_eager_session(&mut engine, |s| s.jvp(&loss, &x, &tan_t_compact))
            .unwrap();
        assert_eq!(
            counts().since(before_compact),
            EagerMaterializationCounts::zero()
        );
        (
            dy_strided.value().unwrap().as_slice::<f32>().unwrap()[0].to_bits(),
            dy_compact.value().unwrap().as_slice::<f32>().unwrap()[0].to_bits(),
        )
    };
    assert_eq!(strided_bits, compact_bits);
}
