//! The contraction plan cache's memory against the allocator (#2742).
//!
//! These tests apply a two-qubit gate to an `n`-qubit state at several positions
//! (the issue's reproducer, at a size CI can afford) and compare what the cache
//! reports with what the allocator holds.
//!
//! What a plan retains changed with `tcontract` 0.15 (tcontract-rs#222). Before,
//! a plan owned one `i64` per element for every scatter role (tables of
//! `3 * 2^(n-2) * 8` B, hundreds of MiB per plan on a large free group), the
//! tables dwarfed everything else the cache reports, and the tests sized their
//! bounds from that formula. Now a plan keeps `ScatterMap`s (`O(rank)` axes:
//! extent, stride, carry delta) plus problem metadata: about 10 KB at `n = 22`.
//! The cache's report (`stats().retained_bytes`) also counts its slot table and
//! the keys' heap, which is up to about 0.6 MB at `n = 22` and depends on which
//! slots were used; the byte bound compares only the plans' own bytes. Formerly
//! the two agreed to within the 2% tolerance because the tables were all of it.
//!
//! So no test here assumes a size: `plan_bytes` reads each plan's bytes as the
//! bound counts them (through the bound itself), and every bound is derived from
//! those. What the tests are about is unchanged: the report matches the
//! allocator, the byte bound evicts the least recently used plan, and a plan
//! over the bound is used and not kept.
//!
//! A test binary of its own: the counting global allocator sees every allocation
//! of the process, so the tests run one at a time under `SERIAL`.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use num_complex::Complex32;
use tenferro_cpu::{CpuEngine, Pool};
use tenferro_einsum::{EinsumOps, EinsumSubscripts};
use tenferro_tensor::Tensor;

struct Counting;

/// Bytes allocated and not yet freed.
static CURRENT: AtomicUsize = AtomicUsize::new(0);
static SERIAL: Mutex<()> = Mutex::new(());

// SAFETY: forwards every call to `System` unchanged and only counts sizes.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: the caller upholds `GlobalAlloc::alloc`'s contract.
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            CURRENT.fetch_add(layout.size(), Ordering::SeqCst);
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: `ptr` came from `alloc` with this `layout`.
        unsafe { System.dealloc(ptr, layout) };
        CURRENT.fetch_sub(layout.size(), Ordering::SeqCst);
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

fn held() -> usize {
    CURRENT.load(Ordering::SeqCst)
}

/// The relative error under which `retained_bytes` must match the allocator.
/// It is the one the tables-sized plans had.
const TOLERANCE: f64 = 0.02;

/// What the allocator holds per plan beyond the report: the `Arc` and slot
/// bookkeeping, and with the `ledger` feature the ledger's records. Measured at
/// `n = 22` for a plan reported at 10,416 B: +16 B without `ledger`, +112 to
/// +144 B with it locally and +220 B on the CI runner (2.07% of the plan, over
/// the relative tolerance by itself). It is a per-plan constant, not a fraction
/// of the plan: against the tables of old it vanished in `TOLERANCE`, against a
/// 10 KB plan it does not. The allowance is 512 B, 2x the largest measured.
const BOOKKEEPING_PER_PLAN: usize = 512;

/// Allocator noise that is not plan memory: lazily built engine state. It is
/// built by the first call, which `Rig::new` makes before the base is taken.
const SLACK: usize = 1 << 20;

/// What the element-wise tables of one plan held at `n = 22` before tcontract#222:
/// `3 * 2^(n-2) * 8`. Used only as a regression ceiling: a plan that retains a
/// sixteenth of this has not got its tables back.
const OLD_TABLE_BYTES: usize = (3usize << (QUBITS - 2)) * 8;
/// Measured plans are at most about 0.51 MB (`ScatterMap`s and block-scatter
/// vectors); this ceiling, 1.5 MiB, leaves 3x margin.
const MAX_PLAN_BYTES: usize = OLD_TABLE_BYTES / 16;

const QUBITS: usize = 22;
/// Positions with distinct contraction axes, so each builds its own plan.
const PAIRS: [(u32, u32); 4] = [(0, 11), (3, 15), (6, 19), (9, 21)];

struct Rig {
    state: Tensor,
    gate: Tensor,
    engine: CpuEngine,
    labels: Vec<u32>,
}

impl Rig {
    fn new() -> Self {
        let state = Tensor::from_vec_col_major(
            vec![2; QUBITS],
            (0..1usize << QUBITS)
                .map(|i| Complex32::new((i % 7) as f32, (i % 3) as f32))
                .collect::<Vec<_>>(),
        )
        .unwrap();
        let gate = Tensor::from_vec_col_major(
            vec![2; 4],
            (0..16)
                .map(|i| Complex32::new(i as f32, 0.0))
                .collect::<Vec<_>>(),
        )
        .unwrap();
        let mut engine = CpuEngine::new(Pool::builder().threads(2).build().unwrap());
        // Recycled outputs would otherwise count as held bytes.
        engine.set_buffer_pool_limit_bytes(0);
        let mut rig = Self {
            state,
            gate,
            engine,
            labels: (0..QUBITS as u32).collect(),
        };
        // The first call builds engine state that is not plan memory (about
        // 12 KB at `n = 22`, 2% of the first plan now); make it before a test
        // takes its base, and start from an empty cache.
        rig.apply(PAIRS[0]);
        rig.engine.plan_cache().clear();
        rig
    }

    /// out[.., p', .., q', ..] = sum_{p,q} G[p', q', p, q] state[.., p, .., q, ..]; dropped.
    fn apply(&mut self, (p, q): (u32, u32)) {
        let out: Vec<u32> = self
            .labels
            .iter()
            .map(|&l| match l {
                l if l == p => 1000,
                l if l == q => 1001,
                l => l,
            })
            .collect();
        let subs = EinsumSubscripts::new(&[&self.labels[..], &[1000, 1001, p, q][..]], &out);
        drop(
            [&self.state, &self.gate]
                .einsum(&subs, &mut self.engine)
                .unwrap(),
        );
    }

    fn retained(&self) -> usize {
        self.engine.plan_cache().stats().retained_bytes
    }
}

/// Resolution of `plan_bytes`, in bytes: the step of the downward sweep.
const SWEEP_STEP: usize = 64;

/// The bytes of each plan of `pairs`, as the byte bound counts them, in
/// insertion order.
///
/// The bound compares the sum of the cached plans' own bytes (not the slot table
/// and key heap that `stats().retained_bytes` adds). That sum is not exposed, so
/// it is read through the bound: insert the plans on a fresh engine, then lower
/// the bound in `SWEEP_STEP` steps; each time the least recently used plan (the
/// first inserted, as nothing is hit) is evicted, the bound just crossed the sum
/// of the plans then cached. Consecutive sums differ by the evicted plan, to
/// within `SWEEP_STEP`. A plan is about 10 KB, so a half plan is a margin 80x
/// the resolution.
fn plan_bytes(pairs: &[(u32, u32)]) -> Vec<usize> {
    let mut rig = Rig::new();
    for &pair in pairs {
        rig.apply(pair);
    }
    let cache = rig.engine.plan_cache();
    // The report is at least the sum of the plan bytes: a safe place to start.
    let mut limit = cache.contraction_stats().retained_bytes;
    let mut entries = pairs.len();
    assert_eq!(cache.contraction_stats().entries, entries);
    // Sum of the cached plans' bytes, to within one step, after each eviction.
    let mut sums = Vec::new();
    while entries > 0 {
        limit = limit.saturating_sub(SWEEP_STEP);
        cache.set_contraction_limit_bytes(limit);
        let now = cache.contraction_stats().entries;
        if now < entries {
            assert_eq!(now, entries - 1, "one plan per step");
            // Before the eviction the sum was in (limit, limit + SWEEP_STEP].
            sums.push(limit + SWEEP_STEP / 2);
            entries = now;
        }
        assert!(limit > 0 || entries == 0, "the sweep reached zero");
    }
    // sums[k] is the sum with plans k.. cached; the last one is one plan.
    sums.push(0);
    sums.windows(2).map(|w| w[0] - w[1]).collect()
}

/// `reported` against `measured` for a comparison that spans `plans` plans: the
/// difference is within `TOLERANCE` of the measured bytes plus the bookkeeping
/// of each plan.
fn within(reported: usize, measured: usize, plans: usize, what: &str) {
    let difference = reported.abs_diff(measured);
    let allowed = (TOLERANCE * measured as f64) as usize + plans * BOOKKEEPING_PER_PLAN;
    println!("{what}: reported {reported} B, allocator {measured} B, difference {difference} B (allowed {allowed} B)");
    assert!(
        difference <= allowed,
        "{what}: reported {reported} B vs allocator {measured} B (difference {difference} B > {allowed} B)"
    );
}

#[test]
fn retained_bytes_tracks_the_allocator_per_plan_and_after_clear() {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut rig = Rig::new();
    let base = held();
    let mut last_retained = rig.retained();
    let mut last_held = held();
    for pair in PAIRS {
        rig.apply(pair);
        let (retained, now) = (rig.retained(), held());
        // A new plan is retained (it adds bytes) and stays `O(rank)`-sized, far
        // under the tables it once held.
        let added = retained - last_retained;
        assert!(added > 0, "{pair:?} added no retained bytes");
        assert!(
            added < MAX_PLAN_BYTES,
            "{pair:?} retains {added} B, over {MAX_PLAN_BYTES} B"
        );
        within(retained - last_retained, now - last_held, 1, "new plan");
        (last_retained, last_held) = (retained, now);
    }
    within(rig.retained(), held() - base, PAIRS.len(), "all plans");

    // A repeat adds nothing.
    rig.apply(PAIRS[0]);
    assert_eq!(rig.retained(), last_retained);

    let before_clear = held();
    let reported = rig.retained();
    rig.engine.plan_cache().clear();
    assert_eq!(rig.retained(), 0);
    within(
        reported,
        before_clear - held(),
        PAIRS.len(),
        "freed by clear()",
    );
    assert!(
        held() - base < SLACK,
        "held {} B above the base",
        held() - base
    );
}

#[test]
fn reset_buffer_pool_keeps_plans_and_the_report_says_so() {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut rig = Rig::new();
    rig.apply(PAIRS[0]);
    let retained = rig.retained();
    let before = held();
    rig.engine.reset_buffer_pool();
    assert_eq!(rig.retained(), retained);
    assert!(before - held() < SLACK, "reset freed {} B", before - held());
    assert!(rig.engine.runtime_cache_stats().retained_bytes >= retained);
    rig.engine.clear_runtime_caches();
    assert_eq!(rig.retained(), 0);
    assert!(held() < before - retained * 98 / 100);
}

#[test]
fn the_byte_bound_evicts_least_recently_used_and_releases_their_tables() {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    // Each plan's bytes as the bound counts them (about 10 KB each).
    let sp = plan_bytes(&PAIRS[..3]);
    // The bound: room for the first two plans and half the third, so two fit
    // and three do not. When the third is stored the least recently used goes
    // (PAIRS[1], below) and PAIRS[0] + PAIRS[2] must fit: that holds when
    // sp[2] <= 2 * sp[1], checked here, not assumed.
    let limit = sp[0] + sp[1] + sp[2] / 2;
    assert!(sp[2] <= 2 * sp[1], "{sp:?}");

    let mut rig = Rig::new();
    let base = held();
    rig.engine.plan_cache().set_contraction_limit_bytes(limit);
    assert_eq!(rig.engine.plan_cache().contraction_limit_bytes(), limit);
    // The calibration order: PAIRS[0], PAIRS[1], then PAIRS[2] below.
    rig.apply(PAIRS[0]);
    rig.apply(PAIRS[1]);
    rig.apply(PAIRS[0]); // PAIRS[1] is now the least recently used.
    assert_eq!(rig.engine.plan_cache().stats().evictions, 0);
    let two = held() - base;
    rig.apply(PAIRS[2]);
    let stats = rig.engine.plan_cache().stats();
    assert_eq!(
        stats.evictions, 1,
        "the third plan overflows the bound once: limit {limit}, plan bytes {sp:?}, {stats:?}"
    );
    assert_eq!(stats.entries, 2);
    // The plans left (PAIRS[0], PAIRS[2]) are under the bound.
    assert!(sp[0] + sp[2] <= limit);
    // The evicted plan's tables are gone from the heap, not only from the count.
    within(stats.retained_bytes, held() - base, 2, "after eviction");
    // Had the evicted plan stayed on the heap, the heap would hold the third
    // plan's bytes more than `two`; half of them is the line.
    assert!(
        held() - base < two + sp[2] / 2,
        "heap grew by a plan: {two} -> {}",
        held() - base
    );

    // Recency, not insertion order, chose the victim: PAIRS[0] is still cached
    // (a hit), PAIRS[1] is not (a miss).
    let hits = rig.engine.plan_cache().stats().hits;
    rig.apply(PAIRS[0]);
    assert_eq!(rig.engine.plan_cache().stats().hits, hits + 1);
    let misses = rig.engine.plan_cache().stats().misses;
    rig.apply(PAIRS[1]);
    assert_eq!(rig.engine.plan_cache().stats().misses, misses + 1);

    // Lowering the bound evicts down to it at once. The cache holds PAIRS[0]
    // (the hit above, so the older) and PAIRS[1] (just stored, the newest). A
    // bound of the newest plan and half the older one cannot hold both, so the
    // least recently used (PAIRS[0]) goes and PAIRS[1] alone is under the bound.
    assert_eq!(rig.engine.plan_cache().stats().entries, 2);
    rig.engine
        .plan_cache()
        .set_contraction_limit_bytes(sp[1] + sp[0] / 2);
    let stats = rig.engine.plan_cache().stats();
    assert_eq!(stats.entries, 1);
    within(
        stats.retained_bytes,
        held() - base,
        1,
        "after lowering the bound",
    );
}

#[test]
fn a_plan_over_the_bound_is_used_and_not_kept() {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    // The plan's bytes as the bound counts them (about 10 KB); a bound of half
    // of that is exceeded by this plan alone, with the sweep's resolution far
    // inside the margin. (A fixed 1 MiB bound is not: it is 100x the plan, and a
    // plan under the bound is rightly kept, `(entries, evictions) == (1, 0)`; the
    // old test's 24 MiB of tables are what made 1 MiB "over".)
    let plan = plan_bytes(&PAIRS[..1])[0];
    assert!(plan > 2 * SWEEP_STEP, "plan bytes {plan}");
    let mut rig = Rig::new();
    rig.engine
        .plan_cache()
        .set_contraction_limit_bytes(plan / 2);
    let base = held();
    rig.apply(PAIRS[0]);
    let stats = rig.engine.plan_cache().contraction_stats();
    // Over the bound: used for the call, never inserted, so nothing to evict.
    assert_eq!((stats.entries, stats.evictions), (0, 0));
    // The plan is freed with the call; nothing but allocator noise stays.
    assert!(
        held() - base < SLACK,
        "held {} B above the base",
        held() - base
    );
    // Every call rebuilds: a miss each time.
    rig.apply(PAIRS[0]);
    assert_eq!(rig.engine.plan_cache().stats().hits, 0);
}
