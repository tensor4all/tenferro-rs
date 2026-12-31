//! Live heap-byte proof that eager backward does not retain primal input `A`
//! for factor-only linalg decompositions (`svd`, `eigh`, `qr`, `cholesky`, `lu`).
//!
//! This binary installs a counting global allocator and runs single-threaded so
//! net live-byte deltas around `drop(a)` directly observe whether the eager
//! residual tape holds a reference to `a`'s matrix payload.

#![cfg(all(feature = "autodiff", not(feature = "ledger")))]

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicIsize, Ordering};
use std::sync::Arc;

use tenferro_ad::{AdContext, EagerRuntime, EagerTensor};
use tenferro_cpu::CpuEngine;
use tenferro_linalg::{EagerLinalgOps, Eigh, Lu, Qr, Svd};
use tenferro_tensor::Tensor;

struct LiveBytesAllocator;

static LIVE_BYTES: AtomicIsize = AtomicIsize::new(0);

// SAFETY: every method forwards to `System` unchanged while tracking net live heap bytes.
unsafe impl GlobalAlloc for LiveBytesAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: `layout` is forwarded directly to the system allocator.
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            LIVE_BYTES.fetch_add(layout.size() as isize, Ordering::Relaxed);
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE_BYTES.fetch_sub(layout.size() as isize, Ordering::Relaxed);
        // SAFETY: `ptr` and `layout` are forwarded directly to the system allocator.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        // SAFETY: all arguments are forwarded directly to the system allocator.
        let new_ptr = unsafe { System.realloc(ptr, layout, new_size) };
        if !new_ptr.is_null() {
            let delta = new_size as isize - layout.size() as isize;
            LIVE_BYTES.fetch_add(delta, Ordering::Relaxed);
        }
        new_ptr
    }
}

#[global_allocator]
static ALLOCATOR: LiveBytesAllocator = LiveBytesAllocator;

fn make_spd(n: usize) -> Tensor {
    let mut data = vec![0.0_f64; n * n];
    for col in 0..n {
        for row in 0..n {
            data[row + col * n] = if row == col {
                (n + 2) as f64 + 0.1 * row as f64
            } else {
                0.05 / (1.0 + row.abs_diff(col) as f64)
            };
        }
    }
    Tensor::from_vec_col_major(vec![n, n], data).unwrap()
}

fn eager_context() -> Arc<EagerRuntime> {
    let ad = AdContext::builder()
        .with_semantic_extension_rules(tenferro_linalg::semantic_ad_rules().unwrap())
        .unwrap()
        .build()
        .unwrap();
    EagerRuntime::with_ad_context(&ad).unwrap()
}

fn assert_primal_input_not_retained(
    op_name: &str,
    n: usize,
    run_op: impl Fn(&Arc<EagerRuntime>, &EagerTensor) -> EagerTensor,
) {
    let ctx = eager_context();
    let payload_bytes = (n * n * std::mem::size_of::<f64>()) as isize;
    let x = ctx.variable_from(make_spd(n)).unwrap();

    // Build an intermediate non-leaf tensor `a = x + x` using a fresh engine
    // that is dropped immediately so `a`'s buffer cannot linger in an engine pool.
    let a = ctx
        .with_eager_session(&mut CpuEngine::serial(), |s| s.add(&x, &x))
        .unwrap();
    let loss = run_op(&ctx, &a);

    let before_drop = LIVE_BYTES.load(Ordering::SeqCst);
    drop(a);
    let after_drop = LIVE_BYTES.load(Ordering::SeqCst);
    let freed = before_drop - after_drop;
    assert!(
        freed >= payload_bytes,
        "{op_name}: dropping intermediate primal input A freed only {freed} bytes \
         (expected >= {payload_bytes} bytes for {n}x{n} f64); eager tape must not retain A"
    );

    // Backward must still succeed without `a` retained.
    let grad_tensor = ctx
        .with_eager_session(&mut CpuEngine::serial(), |s| s.grad(&loss, &x))
        .unwrap();
    let grad = grad_tensor.value().unwrap();
    assert_eq!(
        grad.shape(),
        &[n, n],
        "{op_name}: backward gradient shape mismatch after releasing primal input A"
    );
    assert!(
        grad.as_slice::<f64>()
            .unwrap()
            .iter()
            .all(|v| v.is_finite()),
        "{op_name}: backward gradient contains non-finite values after releasing primal input A"
    );
}

#[test]
fn eager_factor_only_decompositions_release_primal_input_before_backward() {
    // 64x64 f64 = 32 KiB payload: well above allocator metadata noise.
    let n = 64_usize;

    assert_primal_input_not_retained("svd", n, |ctx, a| {
        let Svd { u, s, vh } = ctx
            .with_eager_session(&mut CpuEngine::serial(), |s| s.svd(a))
            .unwrap();
        ctx.with_eager_session(&mut CpuEngine::serial(), |sess| {
            let su = sess.reduce_sum(&u, Some(&[0, 1]))?;
            let ss = sess.reduce_sum(&s, Some(&[0]))?;
            let sv = sess.reduce_sum(&vh, Some(&[0, 1]))?;
            let tmp = sess.add(&su, &ss)?;
            sess.add(&tmp, &sv)
        })
        .unwrap()
    });

    assert_primal_input_not_retained("eigh", n, |ctx, a| {
        let Eigh { values, vectors } = ctx
            .with_eager_session(&mut CpuEngine::serial(), |s| s.eigh(a))
            .unwrap();
        ctx.with_eager_session(&mut CpuEngine::serial(), |sess| {
            let sw = sess.reduce_sum(&values, Some(&[0]))?;
            let sv = sess.reduce_sum(&vectors, Some(&[0, 1]))?;
            sess.add(&sw, &sv)
        })
        .unwrap()
    });

    assert_primal_input_not_retained("qr", n, |ctx, a| {
        let Qr { q, r } = ctx
            .with_eager_session(&mut CpuEngine::serial(), |s| s.qr(a))
            .unwrap();
        ctx.with_eager_session(&mut CpuEngine::serial(), |sess| {
            let sq = sess.reduce_sum(&q, Some(&[0, 1]))?;
            let sr = sess.reduce_sum(&r, Some(&[0, 1]))?;
            sess.add(&sq, &sr)
        })
        .unwrap()
    });

    assert_primal_input_not_retained("cholesky", n, |ctx, a| {
        let l = ctx
            .with_eager_session(&mut CpuEngine::serial(), |s| s.cholesky(a))
            .unwrap();
        ctx.with_eager_session(&mut CpuEngine::serial(), |sess| {
            sess.reduce_sum(&l, Some(&[0, 1]))
        })
        .unwrap()
    });

    assert_primal_input_not_retained("lu", n, |ctx, a| {
        let Lu { l, u, .. } = ctx
            .with_eager_session(&mut CpuEngine::serial(), |s| s.lu(a))
            .unwrap();
        ctx.with_eager_session(&mut CpuEngine::serial(), |sess| {
            let sl = sess.reduce_sum(&l, Some(&[0, 1]))?;
            let su = sess.reduce_sum(&u, Some(&[0, 1]))?;
            sess.add(&sl, &su)
        })
        .unwrap()
    });
}
