//! tenferro-rs#3041: warm `jvp_by_variants` must serve tensor-sized host buffers
//! from `CpuEngine`'s buffer pool rather than issuing unpooled OS allocations.
//!
//! Runs in its own test binary so a counting `GlobalAlloc` does not perturb
//! other tests.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

use tenferro_ad::{EagerRuntime, EagerTensor, Tensor};
use tenferro_cpu::CpuEngine;

/// Allocations at or above this byte size represent tensor payloads rather than
/// fixed-size control/table structures (the test tensors are 16 KiB and 64 KiB,
/// while warm metadata allocations stay well below 8 KiB).
const LARGE_ALLOC_THRESHOLD: usize = 8192;

struct CountingAlloc;

static COUNTING: AtomicBool = AtomicBool::new(false);
static LARGE_ALLOCS: AtomicU64 = AtomicU64::new(0);
static LARGE_BYTES: AtomicU64 = AtomicU64::new(0);
static MAX_ALLOC_BYTES: AtomicUsize = AtomicUsize::new(0);

#[inline]
fn record_alloc(size: usize) {
    if COUNTING.load(Ordering::Relaxed) {
        MAX_ALLOC_BYTES.fetch_max(size, Ordering::Relaxed);
        if size >= LARGE_ALLOC_THRESHOLD {
            LARGE_ALLOCS.fetch_add(1, Ordering::Relaxed);
            LARGE_BYTES.fetch_add(size as u64, Ordering::Relaxed);
        }
    }
}

// SAFETY: forwards every allocation call unchanged to `System`; only records
// allocation sizes into lock-free atomics when `COUNTING` is enabled.
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record_alloc(layout.size());
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record_alloc(layout.size());
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record_alloc(new_size);
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

struct AllocWindow {
    large_allocs: u64,
    large_bytes: u64,
    max_alloc_bytes: usize,
}

fn measure_allocs<T>(f: impl FnOnce() -> T) -> (T, AllocWindow) {
    LARGE_ALLOCS.store(0, Ordering::SeqCst);
    LARGE_BYTES.store(0, Ordering::SeqCst);
    MAX_ALLOC_BYTES.store(0, Ordering::SeqCst);
    COUNTING.store(true, Ordering::SeqCst);
    let out = f();
    COUNTING.store(false, Ordering::SeqCst);
    let window = AllocWindow {
        large_allocs: LARGE_ALLOCS.load(Ordering::SeqCst),
        large_bytes: LARGE_BYTES.load(Ordering::SeqCst),
        max_alloc_bytes: MAX_ALLOC_BYTES.load(Ordering::SeqCst),
    };
    (out, window)
}

fn filled_tensor(shape: &[usize], salt: f32) -> Tensor {
    let n: usize = shape.iter().product();
    let data: Vec<f32> = (0..n).map(|i| ((i % 17) as f32) * 0.01 + salt).collect();
    Tensor::from_vec_col_major(shape.to_vec(), data).unwrap()
}

fn var(ctx: &std::sync::Arc<EagerRuntime>, shape: &[usize], salt: f32) -> EagerTensor {
    ctx.variable_from(filled_tensor(shape, salt)).unwrap()
}

fn constant(ctx: &std::sync::Arc<EagerRuntime>, shape: &[usize], salt: f32) -> EagerTensor {
    ctx.constant_from(filled_tensor(shape, salt)).unwrap()
}

fn assert_chain_jvp_stays_in_pool(shape: &[usize]) {
    let payload_bytes = shape.iter().product::<usize>() * std::mem::size_of::<f32>();
    assert!(
        payload_bytes >= LARGE_ALLOC_THRESHOLD * 2,
        "test payload ({payload_bytes} B) must be well above threshold ({LARGE_ALLOC_THRESHOLD} B)"
    );

    let ctx = EagerRuntime::new().unwrap();
    let mut engine = CpuEngine::serial();
    let x = var(&ctx, shape, 0.1);
    let c = constant(&ctx, shape, 0.2);
    let tan = constant(&ctx, shape, 0.3);

    // Exact `d3_jvp chain` graph: `add(sq, c)` exercises the pass-through
    // tangent copy (`clone_host_tensor_read`) and `jvp` binds `tan` as seed.
    let loss = ctx
        .with_eager_session(&mut engine, |s| {
            let sq = s.mul(&x, &x)?;
            let z = s.add(&sq, &c)?;
            let ex = s.exp(&z)?;
            let th = s.tanh(&ex)?;
            s.reduce_sum(&th, None)
        })
        .unwrap();

    // Warm up variant fragments, prepared derivatives, and CPU buffer pool.
    let expected_bits = {
        let _guard = ctx.no_grad();
        let dy = ctx
            .with_eager_session(&mut engine, |s| s.jvp(&loss, &x, &tan))
            .unwrap();
        dy.value().unwrap().as_slice::<f32>().unwrap()[0].to_bits()
    };

    let pool_after_warm = engine.buffer_pool_stats();
    assert!(
        pool_after_warm.buffers > 0,
        "warm-up must populate the CPU buffer pool (shape {shape:?})"
    );
    let cache_before = ctx.cache_stats().unwrap();

    // Compact host tangent seed: zero tensor-sized OS allocations, pool size
    // unchanged, and bit-identical tangent output on the `jvp_by_variants` path.
    let (dy, compact_allocs) = {
        let _guard = ctx.no_grad();
        measure_allocs(|| {
            ctx.with_eager_session(&mut engine, |s| s.jvp(&loss, &x, &tan))
                .unwrap()
        })
    };
    let bits = dy.value().unwrap().as_slice::<f32>().unwrap()[0].to_bits();
    drop(dy);

    let cache_after = ctx.cache_stats().unwrap();
    assert!(
        cache_after.variant_fragments.hits > cache_before.variant_fragments.hits,
        "warm jvp must execute via jvp_by_variants (shape {shape:?})"
    );
    assert_eq!(
        cache_after.ad_transforms.misses, cache_before.ad_transforms.misses,
        "warm jvp must not fall back to whole-journal AD (shape {shape:?})"
    );
    assert_eq!(bits, expected_bits);
    assert_eq!(
        compact_allocs.large_allocs, 0,
        "warm jvp_by_variants escaped the buffer pool on compact seed (shape {shape:?}): \
         large_allocs={}, large_bytes={}, max_alloc_bytes={}",
        compact_allocs.large_allocs, compact_allocs.large_bytes, compact_allocs.max_alloc_bytes
    );
    assert_eq!(compact_allocs.large_bytes, 0);
    assert!(
        compact_allocs.max_alloc_bytes < LARGE_ALLOC_THRESHOLD,
        "max single alloc {} B reached threshold {} B (shape {shape:?})",
        compact_allocs.max_alloc_bytes,
        LARGE_ALLOC_THRESHOLD
    );
    assert_eq!(
        engine.buffer_pool_stats(),
        pool_after_warm,
        "warm jvp_by_variants must reuse pooled buffers without growing pool capacity (shape {shape:?})"
    );

    // Non-compact (transposed) tangent seed: materializing the seed must also
    // come from the buffer pool once warm.
    let tan_t = ctx
        .with_eager_session(&mut engine, |s| s.transpose(&tan, &[1, 0]))
        .unwrap();
    let expected_strided_bits = {
        let _guard = ctx.no_grad();
        let dy = ctx
            .with_eager_session(&mut engine, |s| s.jvp(&loss, &x, &tan_t))
            .unwrap();
        dy.value().unwrap().as_slice::<f32>().unwrap()[0].to_bits()
    };
    let pool_after_strided_warm = engine.buffer_pool_stats();
    let strided_cache_before = ctx.cache_stats().unwrap();

    let (dy_strided, strided_allocs) = {
        let _guard = ctx.no_grad();
        measure_allocs(|| {
            ctx.with_eager_session(&mut engine, |s| s.jvp(&loss, &x, &tan_t))
                .unwrap()
        })
    };
    let strided_bits = dy_strided.value().unwrap().as_slice::<f32>().unwrap()[0].to_bits();
    drop(dy_strided);

    let strided_cache_after = ctx.cache_stats().unwrap();
    assert!(
        strided_cache_after.variant_fragments.hits > strided_cache_before.variant_fragments.hits,
        "warm strided-seed jvp must execute via jvp_by_variants (shape {shape:?})"
    );
    assert_eq!(
        strided_cache_after.ad_transforms.misses, strided_cache_before.ad_transforms.misses,
        "warm strided-seed jvp must not fall back to whole-journal AD (shape {shape:?})"
    );
    assert_eq!(strided_bits, expected_strided_bits);
    assert_eq!(
        strided_allocs.large_allocs, 0,
        "warm jvp_by_variants escaped the buffer pool on strided seed (shape {shape:?}): \
         large_allocs={}, large_bytes={}, max_alloc_bytes={}",
        strided_allocs.large_allocs, strided_allocs.large_bytes, strided_allocs.max_alloc_bytes
    );
    assert_eq!(strided_allocs.large_bytes, 0);
    assert!(
        strided_allocs.max_alloc_bytes < LARGE_ALLOC_THRESHOLD,
        "max single alloc {} B reached threshold {} B on strided seed (shape {shape:?})",
        strided_allocs.max_alloc_bytes,
        LARGE_ALLOC_THRESHOLD
    );
    assert_eq!(
        engine.buffer_pool_stats(),
        pool_after_strided_warm,
        "warm strided-seed jvp_by_variants must reuse pooled buffers without growing capacity (shape {shape:?})"
    );
}

#[test]
fn warm_jvp_by_variants_never_allocates_tensor_buffers_outside_pool() {
    assert_chain_jvp_stays_in_pool(&[64, 64]);
    assert_chain_jvp_stays_in_pool(&[128, 128]);
}
