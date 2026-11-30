//! Per-node cost of a warm backward (tenferro-rs#2830), reported not asserted:
//! `env -u RUSTFLAGS -u CARGO_ENCODED_RUSTFLAGS cargo test -p tenferro-ad --release --test node_cost -- --ignored --nocapture`.
//!
//! A 200-node `sin` chain plus `reduce_sum`. Reports µs/node at 1 thread and at
//! 8 threads on one shared runtime (the #2829 configuration), and heap
//! allocations per node from a counting global allocator (1 thread, backward
//! phase only).

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use tenferro_ad::{EagerRuntime, Tensor};
use tenferro_cpu::CpuEngine;

struct Counting;
static ALLOCS: AtomicU64 = AtomicU64::new(0);
static BYTES: AtomicU64 = AtomicU64::new(0);

// SAFETY: forwards every call to `System` unchanged; only counts.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        BYTES.fetch_add(l.size() as u64, Ordering::Relaxed);
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, l) }
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        BYTES.fetch_add(l.size() as u64, Ordering::Relaxed);
        unsafe { System.alloc_zeroed(l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        BYTES.fetch_add(n as u64, Ordering::Relaxed);
        unsafe { System.realloc(p, l, n) }
    }
}
#[global_allocator]
static A: Counting = Counting;

const CHAIN: usize = 200;
const NODES: u32 = CHAIN as u32 + 1;

/// One forward + timed backward; returns (backward time, backward allocs, bytes, gradient).
fn once(ctx: &std::sync::Arc<EagerRuntime>) -> (Duration, u64, u64, Vec<f64>) {
    let x = ctx
        .variable_from(Tensor::from_vec_col_major(vec![3], vec![0.3_f64, 0.5, 0.7]).unwrap())
        .unwrap();
    let loss = ctx
        .with_eager_session(&mut CpuEngine::serial(), |s| {
            let mut y = s.sin(&x)?;
            for _ in 1..CHAIN {
                y = s.sin(&y)?;
            }
            s.reduce_sum(&y, None)
        })
        .unwrap();
    let (a0, b0) = (
        ALLOCS.load(Ordering::Relaxed),
        BYTES.load(Ordering::Relaxed),
    );
    let t = Instant::now();
    ctx.with_eager_session(&mut CpuEngine::serial(), |s| s.backward(&loss))
        .unwrap();
    let dt = t.elapsed();
    let (a1, b1) = (
        ALLOCS.load(Ordering::Relaxed),
        BYTES.load(Ordering::Relaxed),
    );
    let g = x
        .grad()
        .unwrap()
        .unwrap()
        .as_slice::<f64>()
        .unwrap()
        .to_vec();
    assert!(g.iter().all(|v| v.is_finite()));
    (dt, a1 - a0, b1 - b0, g)
}

fn per_node(ctx: &std::sync::Arc<EagerRuntime>, reps: usize) -> Duration {
    let total: Duration = (0..reps).map(|_| once(ctx).0).sum();
    total / reps as u32 / NODES
}

/// The gradient is bit-identical across runs (a change here is a bug).
#[test]
fn warm_backward_gradient_is_deterministic() {
    let ctx = EagerRuntime::new().unwrap();
    let cold = once(&ctx).3;
    let warm = once(&ctx).3;
    assert_eq!(cold, warm);
}

#[test]
#[ignore = "timing report"]
fn node_cost_report() {
    let ctx = EagerRuntime::new().unwrap();
    per_node(&ctx, 20);
    let (_, allocs, bytes, g) = once(&ctx);
    eprintln!(
        "allocs/node = {:.2}, bytes/node = {:.0}, grad = {:?}",
        allocs as f64 / NODES as f64,
        bytes as f64 / NODES as f64,
        g
    );
    for round in 0..3 {
        let one = per_node(&ctx, 300);
        eprintln!(
            "round {round}: 1 thread: {:.3} us/node",
            one.as_secs_f64() * 1e6
        );
        let shared = EagerRuntime::new().unwrap();
        per_node(&shared, 20);
        let per: Vec<Duration> = std::thread::scope(|scope| {
            let hs: Vec<_> = (0..8)
                .map(|_| scope.spawn(|| per_node(&shared, 300)))
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let mean = per.iter().sum::<Duration>() / 8;
        eprintln!(
            "round {round}: 8 threads shared: {:.3} us/node",
            mean.as_secs_f64() * 1e6
        );
    }
}
