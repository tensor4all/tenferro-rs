//! The workspace cache, the reuse-miss report and the out-of-memory retry, against a fake pool
//! and a device (#2998).

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Mutex;

use super::{
    allocate, trace_line, Counters, Event, Histogram, IdleCache, IdleModel, Ledger, Pool, Release,
    Snapshot,
};

const GIB: u64 = 1 << 30;
const MIB: u64 = 1 << 20;

/// One reserved block of the fake pool.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Block {
    bytes: u64,
    in_use: bool,
    /// Freed in stream order but not yet completed: a trim cannot release it before a
    /// synchronization, as `cuMemPoolTrimTo` cannot release a block whose free is outstanding.
    free_pending: bool,
    released: bool,
}

#[derive(Debug, Default)]
struct State {
    blocks: Vec<Block>,
    /// The device's memory: reserving past it fails with out-of-memory.
    capacity: u64,
    attempts: u64,
    synchronizations: u64,
    /// Serve a request from the *largest* idle block that holds it instead of the smallest:
    /// the driver's choice among idle blocks is not documented, and this is the choice that
    /// makes an 8 GiB request take the 8 GiB + 64 MiB block the next workspace needs.
    worst_fit: bool,
    trims: Vec<usize>,
}

impl State {
    fn reserved(&self) -> u64 {
        self.blocks
            .iter()
            .filter(|b| !b.released)
            .map(|b| b.bytes)
            .sum()
    }

    fn used(&self) -> u64 {
        self.blocks
            .iter()
            .filter(|b| !b.released && b.in_use)
            .map(|b| b.bytes)
            .sum()
    }
}

/// A pool of whole blocks, as the driver's pool behaves for blocks this large: a request is
/// served by an idle block that holds it (the smallest, or with `worst_fit` the largest) and
/// otherwise reserves a new block of exactly its size; blocks are never merged or split.
#[derive(Clone)]
struct FakePool(Rc<RefCell<State>>);

/// A live allocation of the fake pool; dropping it frees its block in stream order.
struct FakeBuffer {
    id: usize,
    state: Rc<RefCell<State>>,
}

impl Drop for FakeBuffer {
    fn drop(&mut self) {
        let mut state = self.state.borrow_mut();
        let block = &mut state.blocks[self.id];
        block.in_use = false;
        block.free_pending = true;
    }
}

impl FakePool {
    fn new(capacity: u64) -> Self {
        FakePool(Rc::new(RefCell::new(State {
            capacity,
            ..State::default()
        })))
    }

    /// Reserve an idle block of `bytes` whose free has completed.
    fn with_idle(self, bytes: u64) -> Self {
        self.0.borrow_mut().blocks.push(Block {
            bytes,
            in_use: false,
            free_pending: false,
            released: false,
        });
        self
    }

    fn alloc(&mut self, bytes: u64) -> t4a_cuda_runtime::Result<FakeBuffer> {
        let mut state = self.0.borrow_mut();
        state.attempts += 1;
        // A completed free and an outstanding one are both reusable in stream order.
        let fit = state
            .blocks
            .iter()
            .enumerate()
            .filter(|(_, b)| !b.released && !b.in_use && b.bytes >= bytes)
            .min_by_key(|(_, b)| {
                if state.worst_fit {
                    u64::MAX - b.bytes
                } else {
                    b.bytes
                }
            })
            .map(|(id, _)| id);
        let id = match fit {
            Some(id) => id,
            None => {
                if state.reserved() + bytes > state.capacity {
                    return Err(t4a_cuda_runtime::Error::OutOfMemory {
                        bytes: bytes as usize,
                    });
                }
                state.blocks.push(Block {
                    bytes,
                    in_use: false,
                    free_pending: false,
                    released: false,
                });
                state.blocks.len() - 1
            }
        };
        state.blocks[id].in_use = true;
        state.blocks[id].free_pending = false;
        Ok(FakeBuffer {
            id,
            state: self.0.clone(),
        })
    }

    fn worst_fit(self) -> Self {
        self.0.borrow_mut().worst_fit = true;
        self
    }

    fn reserved(&self) -> u64 {
        self.0.borrow().reserved()
    }

    fn trims(&self) -> usize {
        self.0.borrow().trims.len()
    }

    fn synchronizations(&self) -> u64 {
        self.0.borrow().synchronizations
    }

    fn attempts(&self) -> u64 {
        self.0.borrow().attempts
    }
}

impl Pool for FakePool {
    fn pool_bytes(&self) -> (u64, u64) {
        let state = self.0.borrow();
        (state.reserved(), state.used())
    }

    fn synchronize(&mut self) -> t4a_cuda_runtime::Result<()> {
        let mut state = self.0.borrow_mut();
        state.synchronizations += 1;
        for block in &mut state.blocks {
            block.free_pending = false;
        }
        Ok(())
    }

    fn trim_to(&mut self, keep_bytes: usize) -> t4a_cuda_runtime::Result<()> {
        let mut state = self.0.borrow_mut();
        state.trims.push(keep_bytes);
        // Release idle, completed blocks until fewer than `keep_bytes` stay reserved.
        for id in 0..state.blocks.len() {
            if state.reserved() < keep_bytes as u64 {
                break;
            }
            let block = state.blocks[id];
            if !block.released && !block.in_use && !block.free_pending {
                state.blocks[id].released = true;
            }
        }
        Ok(())
    }
}

/// Run [`allocate`] on the fake pool with no model and no cache, collecting the events.
fn run(
    pool: &mut FakePool,
    bytes: u64,
    counters: &Counters,
    events: &mut Vec<Event>,
) -> t4a_cuda_runtime::Result<FakeBuffer> {
    allocate(
        pool,
        bytes as usize,
        Ledger {
            counters,
            model: None,
            cached: &Histogram::default,
        },
        |_| 0,
        |event| events.push(event.clone()),
        |pool| pool.alloc(bytes),
    )
}

/// What a runtime holds besides the pool: its counters, its idle model and its workspace cache.
#[derive(Default)]
struct Runtime {
    counters: Counters,
    model: Mutex<IdleModel>,
    cache: RefCell<IdleCache<FakeBuffer>>,
    events: RefCell<Vec<Event>>,
    /// Keep the cached blocks when a request is about to grow the pool, as `03780193e` did,
    /// for a comparison with the production rule.
    keep_cache_on_growth: bool,
}

impl Runtime {
    /// An allocation through [`allocate`], with the model and the cache's histogram as the
    /// production runtime passes them (`CudaRuntime::pool_allocate`).
    fn alloc(&self, pool: &mut FakePool, bytes: u64) -> t4a_cuda_runtime::Result<FakeBuffer> {
        let cached = || self.cache.borrow().histogram();
        allocate(
            pool,
            bytes as usize,
            Ledger {
                counters: &self.counters,
                model: Some(&self.model),
                cached: &cached,
            },
            |which| {
                let released = match which {
                    Release::Serving(_) if self.keep_cache_on_growth => Vec::new(),
                    Release::Serving(bytes) => {
                        self.cache.borrow_mut().take(bytes).into_iter().collect()
                    }
                    Release::All => self.cache.borrow_mut().drain(),
                };
                self.release(released)
            },
            |event| self.events.borrow_mut().push(event.clone()),
            |pool| pool.alloc(bytes),
        )
    }

    /// A tensor's free: its block goes back to the pool, and the model records it.
    fn free(&self, buffer: FakeBuffer, bytes: u64) {
        self.model.lock().expect("model").freed(bytes);
        drop(buffer);
    }

    /// Cached blocks handed back to the pool; returns their bytes.
    fn release(&self, blocks: Vec<(u64, FakeBuffer)>) -> u64 {
        let mut released = 0;
        for (bytes, block) in blocks {
            self.counters.note_evicted(bytes);
            self.free(block, bytes);
            released += bytes;
        }
        released
    }

    /// A workspace, as `cutensor::RuntimePool::take` borrows one: best fit from the cache, else
    /// the cached blocks smaller than it go back to the pool and it is allocated.
    fn workspace(&self, pool: &mut FakePool, bytes: u64) -> (u64, FakeBuffer) {
        let hit = self.cache.borrow_mut().take(bytes);
        self.counters.note_cache(hit.is_some());
        if let Some(block) = hit {
            return block;
        }
        let evicted = self.cache.borrow_mut().evict_below(bytes);
        self.release(evicted);
        (bytes, self.alloc(pool, bytes).expect("workspace"))
    }

    /// The workspace's return when its call is enqueued; what the cap does not keep goes back
    /// to the pool.
    fn give_back(&self, (bytes, block): (u64, FakeBuffer)) {
        let removed = self.cache.borrow_mut().put(bytes, block);
        self.release(removed);
    }

    fn misses(&self) -> usize {
        self.events
            .borrow()
            .iter()
            .filter(|event| matches!(event, Event::ReuseMiss { .. }))
            .count()
    }
}

/// The #3010 A100 trace at contractions 117 and 118, replayed: three 8 GiB blocks and
/// 1.16 GiB of small ones idle, one 8 GiB block taken by the input. The 8 GiB output reuses an
/// idle block; the 8 GiB + 64 MiB workspace fits no idle block although 9.4 GB is idle, so the
/// pool grows. The miss is reported with the request and the modelled idle blocks, which show
/// the size mismatch, and nothing is trimmed or synchronized.
#[test]
fn a_reuse_miss_is_reported_with_the_request_and_the_idle_blocks_and_trims_nothing() {
    let small = 1_241_513_984;
    let mut pool = FakePool::new(80 * GIB)
        .with_idle(8 * GIB)
        .with_idle(8 * GIB)
        .with_idle(8 * GIB)
        .with_idle(small);
    let runtime = Runtime::default();
    {
        let mut model = runtime.model.lock().expect("model");
        for bytes in [8 * GIB, 8 * GIB, 8 * GIB, small] {
            model.freed(bytes);
        }
    }
    let input = runtime.alloc(&mut pool, 8 * GIB).expect("input");
    let reserved_before_step = pool.reserved();
    assert_eq!(
        reserved_before_step, 27_011_317_760,
        "contraction 117's reserved bytes"
    );

    let output = runtime.alloc(&mut pool, 8 * GIB).expect("output");
    assert_eq!(runtime.misses(), 0, "the output reuses an idle 8 GiB block");
    let workspace_bytes = 8 * GIB + 64 * MIB;
    let workspace = runtime
        .alloc(&mut pool, workspace_bytes)
        .expect("workspace");

    assert_eq!(
        *runtime.events.borrow(),
        vec![Event::ReuseMiss {
            request_bytes: workspace_bytes,
            idle_before: 8 * GIB + small,
            reserved_before: reserved_before_step,
            grown_bytes: 8_657_043_456,
            modelled_idle: Histogram {
                sizes: vec![(8 * GIB, 1), (small, 1)],
                other_blocks: 0,
                other_bytes: 0,
            },
            cached_idle: Histogram::default(),
        }]
    );
    assert_eq!(pool.trims(), 0);
    assert_eq!(pool.synchronizations(), 0);
    assert_eq!(pool.reserved(), reserved_before_step + workspace_bytes);
    assert_eq!(
        runtime.counters.snapshot(),
        Snapshot {
            reuse_misses: 1,
            ..Snapshot::default()
        }
    );
    drop((input, output, workspace));
}

/// The competition the A100 traces point at, replayed on a pool that serves an 8 GiB request
/// from the largest idle block. A step holds an 8 GiB input, asks for an 8 GiB output and an
/// 8 GiB + 64 MiB workspace, then frees the input. With the workspace allocated from the pool
/// like a tensor, an output takes the workspace's block, the next workspace misses, and the
/// pool ends at 44.4 GB for 16 GiB live. With the workspace cached, only the first workspace
/// allocates: no step misses, trims, synchronizes or grows the pool after the first, which
/// ends at 27.1 GB (two 8 GiB blocks, the workspace and the small blocks).
#[test]
fn a_cached_workspace_is_not_taken_by_a_tensor_so_later_steps_do_not_miss() {
    let workspace_bytes = 8 * GIB + 64 * MIB;
    let steps = 6;

    // The trace's 1.16 GiB of small idle blocks: with them the idle bytes cover a workspace
    // that no idle block holds, which is what makes a growth a miss.
    let small = 1_241_513_984;

    // Without the cache: the workspace goes back to the pool.
    let mut pool = FakePool::new(400 * GIB).worst_fit().with_idle(small);
    let runtime = Runtime::default();
    let mut live = runtime.alloc(&mut pool, 8 * GIB).expect("first input");
    let mut grown_steps = 0;
    for step in 0..steps {
        let reserved = pool.reserved();
        let output = runtime.alloc(&mut pool, 8 * GIB).expect("output");
        let workspace = runtime
            .alloc(&mut pool, workspace_bytes)
            .expect("workspace");
        runtime.free(workspace, workspace_bytes);
        runtime.free(std::mem::replace(&mut live, output), 8 * GIB);
        if step > 0 && pool.reserved() > reserved {
            grown_steps += 1;
        }
    }
    // Steps 2 and 3 each miss: an output took the idle workspace block, and the workspace
    // fitted neither the idle 8 GiB block nor the small ones. The pool keeps two 8 GiB blocks
    // and three workspace-sized ones.
    assert_eq!((grown_steps, runtime.misses()), (2, 2));
    assert_eq!(
        pool.reserved(),
        2 * 8 * GIB + 3 * workspace_bytes + small,
        "44.4 GB reserved for 16 GiB live"
    );
    drop(live);

    // With the cache.
    let mut pool = FakePool::new(400 * GIB).worst_fit().with_idle(small);
    let runtime = Runtime::default();
    let mut live = runtime.alloc(&mut pool, 8 * GIB).expect("first input");
    let mut reserved_after_first = None;
    for _ in 0..steps {
        let output = runtime.alloc(&mut pool, 8 * GIB).expect("output");
        let workspace = runtime.workspace(&mut pool, workspace_bytes);
        assert!(workspace.0 >= workspace_bytes);
        runtime.give_back(workspace);
        runtime.free(std::mem::replace(&mut live, output), 8 * GIB);
        reserved_after_first.get_or_insert(pool.reserved());
    }
    assert_eq!(runtime.misses(), 0);
    assert_eq!(pool.trims(), 0);
    assert_eq!(pool.synchronizations(), 0);
    assert_eq!(Some(pool.reserved()), reserved_after_first);
    assert_eq!(pool.reserved(), 16 * GIB + workspace_bytes + small);
    let totals = runtime.counters.snapshot();
    assert_eq!(
        (totals.cache_hits, totals.cache_misses),
        (steps as u64 - 1, 1)
    );
    drop(live);
}

/// A request an idle block holds, and a growth the idle bytes could not have covered, are not
/// misses.
#[test]
fn a_served_request_and_a_growth_beyond_the_idle_bytes_are_not_misses() {
    let mut pool = FakePool::new(80 * GIB).with_idle(4 * GIB);
    let counters = Counters::default();
    let mut events = Vec::new();
    let served = run(&mut pool, 3 * GIB, &counters, &mut events).expect("served");
    let grown = run(&mut pool, 2 * GIB, &counters, &mut events).expect("grown");
    assert!(events.is_empty());
    assert_eq!(pool.trims(), 0);
    assert_eq!(pool.synchronizations(), 0);
    assert_eq!(pool.reserved(), 6 * GIB);
    drop((served, grown));
}

/// The cache serves the smallest block that holds a request and of which the request is more
/// than half; it never splits a block, and a block twice the request or larger stays cached.
#[test]
fn the_cache_serves_the_smallest_block_more_than_half_used() {
    let mut cache = IdleCache::default();
    for bytes in [100_u64, 300, 1000] {
        cache.put(bytes, bytes);
    }
    assert_eq!(cache.bytes(), 1400);
    assert_eq!(cache.take(90), Some((100, 100)));
    assert_eq!(cache.take(150), None, "300 is twice 150: not served");
    assert_eq!(cache.take(151), Some((300, 300)));
    assert_eq!(cache.take(1001), None, "no block holds it");
    assert_eq!(cache.take(501), Some((1000, 1000)));
    assert_eq!(cache.bytes(), 0);
    assert_eq!(cache.take(1), None);
}

/// Eviction hands back exactly the blocks smaller than the request; a drain hands back all,
/// and the byte total follows.
#[test]
fn eviction_returns_the_smaller_blocks_and_a_drain_returns_all() {
    let mut cache = IdleCache::default();
    for bytes in [10_u64, 10, 40, 160] {
        cache.put(bytes, bytes);
    }
    assert_eq!(
        cache.histogram(),
        Histogram {
            sizes: vec![(160, 1), (40, 1), (10, 2)],
            other_blocks: 0,
            other_bytes: 0,
        }
    );
    let mut evicted = cache.evict_below(40);
    evicted.sort_unstable();
    assert_eq!(evicted, vec![(10, 10), (10, 10)]);
    assert_eq!(cache.bytes(), 200);
    let mut drained = cache.drain();
    drained.sort_unstable();
    assert_eq!(drained, vec![(40, 40), (160, 160)]);
    assert_eq!(cache.bytes(), 0);
    assert_eq!(cache.histogram(), Histogram::default());
}

/// The cache never holds more than its cap: a put beyond it hands back the blocks put longest
/// ago, a block larger than the cap is handed back at once, and a zero cap keeps nothing.
#[test]
fn the_cache_keeps_at_most_its_cap_and_hands_back_the_oldest_blocks() {
    let mut cache = IdleCache::with_cap(1000);
    assert_eq!(cache.put(400, 'a'), vec![]);
    assert_eq!(cache.put(300, 'b'), vec![]);
    assert_eq!(cache.put(200, 'c'), vec![]);
    assert_eq!(cache.bytes(), 900);
    assert_eq!(
        cache.put(250, 'd'),
        vec![(400, 'a')],
        "1150 bytes: the oldest goes"
    );
    assert_eq!(cache.bytes(), 750);
    assert_eq!(
        cache.put(700, 'e'),
        vec![(300, 'b'), (200, 'c')],
        "1450 bytes: oldest first until 1000 or fewer"
    );
    assert_eq!(cache.bytes(), 950);
    assert_eq!(
        cache.put(1001, 'f'),
        vec![(1001, 'f')],
        "larger than the cap"
    );
    assert_eq!(cache.put(300, 'g'), vec![(250, 'd')]);
    assert_eq!(cache.bytes(), 1000, "exactly the cap is kept");
    assert_eq!(cache.take(151), Some((300, 'g')));
    assert_eq!(cache.take(351), Some((700, 'e')));
    assert_eq!(cache.bytes(), 0);

    let mut off = IdleCache::with_cap(0);
    assert_eq!(off.put(1, 'x'), vec![(1, 'x')]);
    assert_eq!(off.bytes(), 0);
}

/// A workspace block returned beyond the cap goes back to the pool, counted as evicted, and the
/// pool's idle block then serves a tensor without growing.
#[test]
fn a_workspace_returned_beyond_the_cap_goes_back_to_the_pool() {
    let mut pool = FakePool::new(80 * GIB);
    let runtime = Runtime {
        cache: RefCell::new(IdleCache::with_cap(10 * GIB)),
        ..Runtime::default()
    };
    let first = runtime.workspace(&mut pool, 8 * GIB);
    let second = runtime.workspace(&mut pool, 4 * GIB);
    runtime.give_back(first);
    runtime.give_back(second);
    assert_eq!(
        runtime.cache.borrow().histogram().sizes,
        vec![(4 * GIB, 1)],
        "12 GiB is over the cap: the 8 GiB block, returned first, went back"
    );
    assert_eq!(runtime.counters.snapshot().cache_evicted_bytes, 8 * GIB);
    assert_eq!(pool.reserved(), 12 * GIB);
    let tensor = runtime.alloc(&mut pool, 8 * GIB).expect("a tensor");
    assert_eq!(pool.reserved(), 12 * GIB, "served by the returned block");
    drop(tensor);
}

/// A request larger than the pool's idle bytes takes back the cached block a workspace of its
/// size would take, and reuses it instead of growing the pool. A request the idle bytes cover,
/// and a request of half a cached block or less, leave the cache alone.
#[test]
fn a_request_about_to_grow_the_pool_takes_back_the_cached_block_that_serves_it() {
    let mut pool = FakePool::new(80 * GIB);
    let runtime = Runtime::default();
    let workspace = runtime.workspace(&mut pool, 3 * GIB);
    runtime.give_back(workspace);
    let idle = runtime.alloc(&mut pool, 2 * GIB).expect("a tensor");
    // Pool: the cached 3 GiB block, and a 2 GiB block a tensor freed.
    let cached_reserved = pool.reserved();
    assert_eq!(runtime.counters.snapshot().cache_reclaims, 1);
    assert_eq!(
        cached_reserved,
        3 * GIB,
        "the 2 GiB tensor reused the block"
    );
    drop(idle);

    // Idle bytes cover the request: the cache is untouched.
    let mut pool = FakePool::new(80 * GIB);
    let runtime = Runtime::default();
    let workspace = runtime.workspace(&mut pool, 3 * GIB);
    runtime.give_back(workspace);
    let freed = runtime.alloc(&mut pool, GIB).expect("a tensor");
    assert_eq!(
        pool.reserved(),
        4 * GIB,
        "1 GiB is half of 3 GiB or less: grown"
    );
    runtime.free(freed, GIB);
    let served = runtime.alloc(&mut pool, GIB).expect("idle covers it");
    assert_eq!(pool.reserved(), 4 * GIB);
    assert_eq!(runtime.cache.borrow().bytes(), 3 * GIB);
    assert_eq!(runtime.counters.snapshot().cache_reclaims, 0);
    assert!(runtime.events.borrow().is_empty());
    drop(served);
}

/// The climb the A100 run at `03780193e` showed, replayed: each run contracts an 8 GiB input
/// into an 8 GiB output with an 8 GiB + 64 MiB workspace, then holds two more 8 GiB tensors at
/// once. Keeping the cached workspace while the second tensor grows the pool ends at
/// 32 GiB + 64 MiB reserved; handing it back first ends at 24 GiB + 64 MiB, and the pool
/// grows in neither after the first run, with no reuse miss and no trim or synchronization.
#[test]
fn handing_the_cache_back_before_growth_stops_reserved_from_climbing() {
    let workspace_bytes = 8 * GIB + 64 * MIB;
    let replay = |keep_cache_on_growth: bool| {
        let mut pool = FakePool::new(400 * GIB);
        let runtime = Runtime {
            keep_cache_on_growth,
            ..Runtime::default()
        };
        let mut live = runtime.alloc(&mut pool, 8 * GIB).expect("input");
        let mut reserved_per_run = Vec::new();
        for _ in 0..3 {
            let output = runtime.alloc(&mut pool, 8 * GIB).expect("output");
            let workspace = runtime.workspace(&mut pool, workspace_bytes);
            runtime.give_back(workspace);
            runtime.free(std::mem::replace(&mut live, output), 8 * GIB);
            let first = runtime.alloc(&mut pool, 8 * GIB).expect("tensor");
            let second = runtime.alloc(&mut pool, 8 * GIB).expect("tensor");
            runtime.free(first, 8 * GIB);
            runtime.free(second, 8 * GIB);
            reserved_per_run.push(pool.reserved());
        }
        assert_eq!(runtime.misses(), 0);
        assert_eq!((pool.trims(), pool.synchronizations()), (0, 0));
        drop(live);
        (reserved_per_run, runtime.counters.snapshot())
    };

    let (kept, kept_totals) = replay(true);
    assert_eq!(kept, vec![32 * GIB + 64 * MIB; 3]);
    assert_eq!((kept_totals.cache_hits, kept_totals.cache_misses), (2, 1));

    let (handed_back, totals) = replay(false);
    assert_eq!(handed_back, vec![24 * GIB + 64 * MIB; 3]);
    // Each run's second tensor takes the workspace block back, and the next run's workspace
    // takes it again from the pool's idle blocks: a cache miss, not a growth.
    assert_eq!(
        (
            totals.cache_hits,
            totals.cache_misses,
            totals.cache_reclaims
        ),
        (0, 3, 3)
    );
    assert_eq!(totals.cache_evicted_bytes, 3 * workspace_bytes);
}

/// The model replays frees, best-fit reuse with the remainder left idle, the unused part of a
/// growth, and a clear.
#[test]
fn the_idle_model_replays_frees_reuse_and_growth() {
    let mut model = IdleModel::default();
    model.freed(8 * GIB);
    model.freed(8 * GIB + 64 * MIB);
    model.freed(0);
    model.served(8 * GIB, 0);
    assert_eq!(
        model.histogram().sizes,
        vec![(8 * GIB + 64 * MIB, 1)],
        "the exact fit is taken"
    );
    model.served(GIB, 0);
    assert_eq!(model.histogram().sizes, vec![(7 * GIB + 64 * MIB, 1)]);
    model.served(MIB, 2 * MIB);
    assert_eq!(
        model.histogram().sizes,
        vec![(7 * GIB + 64 * MIB, 1), (MIB, 1)]
    );
    model.served(64 * GIB, 0);
    assert_eq!(
        model.histogram().sizes.len(),
        2,
        "no block holds it: unchanged"
    );
    model.clear();
    assert_eq!(model.histogram(), Histogram::default());
}

/// A histogram lists the largest sizes one by one and folds the rest into a count and bytes.
#[test]
fn a_histogram_lists_the_largest_sizes_and_folds_the_rest() {
    let mut model = IdleModel::default();
    for bytes in 1..=(super::HISTOGRAM_SIZES as u64 + 2) {
        model.freed(bytes);
        model.freed(bytes);
    }
    let histogram = model.histogram();
    assert_eq!(histogram.sizes.len(), super::HISTOGRAM_SIZES);
    assert_eq!(histogram.sizes[0], (super::HISTOGRAM_SIZES as u64 + 2, 2));
    assert_eq!(histogram.other_blocks, 4);
    assert_eq!(histogram.other_bytes, 2 * (1 + 2));
}

/// Out of memory with a cached block and an idle block the request does not fit: the cached
/// block goes back to the pool first, then synchronize, trim to zero, and the one retry gets
/// the memory both returned. The model is emptied with the pool.
#[test]
fn an_out_of_memory_request_releases_the_cache_and_is_retried_once_after_a_trim_to_zero() {
    let mut pool = FakePool::new(10 * GIB).with_idle(3 * GIB);
    let runtime = Runtime::default();
    runtime.model.lock().expect("model").freed(3 * GIB);
    let cached = runtime.alloc(&mut pool, 3 * GIB).expect("a workspace");
    runtime.give_back((3 * GIB, cached));
    let idle = runtime.alloc(&mut pool, 4 * GIB).expect("a tensor");
    runtime.free(idle, 4 * GIB);
    runtime.events.borrow_mut().clear();

    let buffer = runtime.alloc(&mut pool, 8 * GIB).expect("the retry fits");
    assert_eq!(
        *runtime.events.borrow(),
        vec![Event::Retry {
            bytes: 8 * GIB,
            retries: 1,
            trimmed_bytes: 7 * GIB,
            succeeded: true,
        }]
    );
    assert_eq!(runtime.cache.borrow().bytes(), 0);
    assert_eq!(pool.synchronizations(), 1);
    assert_eq!(pool.0.borrow().trims, vec![0]);
    assert_eq!(pool.reserved(), 8 * GIB);
    assert_eq!(
        runtime.model.lock().expect("model").histogram(),
        Histogram::default()
    );
    assert_eq!(
        runtime.counters.snapshot(),
        Snapshot {
            retries: 1,
            retry_trimmed_bytes: 7 * GIB,
            cache_evicted_bytes: 3 * GIB,
            ..Snapshot::default()
        }
    );
    drop(buffer);
}

/// A request the trimmed device still cannot hold is retried exactly once and returns the
/// retry's out-of-memory error.
#[test]
fn a_retry_that_runs_out_of_memory_again_is_not_retried_twice() {
    let mut pool = FakePool::new(10 * GIB).with_idle(2 * GIB);
    let counters = Counters::default();
    let mut events = Vec::new();
    let result = run(&mut pool, 12 * GIB, &counters, &mut events);
    assert!(matches!(
        result,
        Err(t4a_cuda_runtime::Error::OutOfMemory { bytes }) if bytes as u64 == 12 * GIB
    ));
    assert_eq!(pool.attempts(), 2);
    assert_eq!(
        events,
        vec![Event::Retry {
            bytes: 12 * GIB,
            retries: 1,
            trimmed_bytes: 2 * GIB,
            succeeded: false,
        }]
    );
    assert_eq!(counters.snapshot().retry_failures, 1);
}

/// An error other than out-of-memory is the caller's, returned without a retry or a trim.
#[test]
fn an_error_other_than_out_of_memory_is_returned_without_a_retry() {
    let mut pool = FakePool::new(10 * GIB).with_idle(2 * GIB);
    let counters = Counters::default();
    let mut events = Vec::new();
    let mut attempts = 0;
    let mut released = false;
    let result: t4a_cuda_runtime::Result<()> = allocate(
        &mut pool,
        8,
        Ledger {
            counters: &counters,
            model: None,
            cached: &Histogram::default,
        },
        |_| {
            released = true;
            0
        },
        |event| events.push(event.clone()),
        |_| {
            attempts += 1;
            Err(t4a_cuda_runtime::Error::Broken {
                detail: "injected".to_owned(),
            })
        },
    );
    assert!(matches!(
        result,
        Err(t4a_cuda_runtime::Error::Broken { .. })
    ));
    assert_eq!(attempts, 1);
    assert!(!released);
    assert!(events.is_empty());
    assert_eq!(pool.trims(), 0);
}

/// The injected failure stands in for the first attempt only, and counts down per call.
#[test]
fn an_injected_failure_drives_the_retry_without_asking_the_pool_first() {
    let mut pool = FakePool::new(10 * GIB).with_idle(6 * GIB);
    let counters = Counters::default();
    let mut events = Vec::new();
    super::inject_out_of_memory(1);
    let buffer = run(&mut pool, GIB, &counters, &mut events).expect("the retry");
    assert_eq!(pool.attempts(), 1, "only the retry reached the pool");
    assert_eq!(
        events,
        vec![Event::Retry {
            bytes: GIB,
            retries: 1,
            trimmed_bytes: 6 * GIB,
            succeeded: true,
        }]
    );
    drop(buffer);
    let again = run(&mut pool, GIB, &counters, &mut events).expect("no injection left");
    assert_eq!(events.len(), 1);
    drop(again);
}

/// Each event prints one `TENFERRO_CUDA_POOL_TRACE` line with its numbers and the runtime's
/// totals.
#[test]
fn each_event_prints_one_trace_line_with_its_numbers() {
    let totals = Snapshot {
        retries: 1,
        retry_failures: 2,
        retry_trimmed_bytes: 3,
        reuse_misses: 4,
        cache_hits: 5,
        cache_misses: 6,
        cache_evicted_bytes: 7,
        cache_reclaims: 8,
    };
    assert_eq!(
        trace_line(
            &Event::Retry {
                bytes: 10,
                retries: 1,
                trimmed_bytes: 20,
                succeeded: true,
            },
            &totals
        ),
        "tenferro-gpu: TENFERRO_CUDA_POOL_TRACE alloc retry bytes 10 retries 1 trimmed_bytes 20 \
         outcome ok total_retries 1 total_retry_failures 2 total_retry_trimmed_bytes 3 \
         total_reuse_misses 4 total_cache_hits 5 total_cache_misses 6 \
         total_cache_evicted_bytes 7 total_cache_reclaims 8"
    );
    assert_eq!(
        trace_line(
            &Event::Retry {
                bytes: 10,
                retries: 1,
                trimmed_bytes: 0,
                succeeded: false,
            },
            &Snapshot::default()
        ),
        "tenferro-gpu: TENFERRO_CUDA_POOL_TRACE alloc retry bytes 10 retries 1 trimmed_bytes 0 \
         outcome out_of_memory total_retries 0 total_retry_failures 0 \
         total_retry_trimmed_bytes 0 total_reuse_misses 0 total_cache_hits 0 \
         total_cache_misses 0 total_cache_evicted_bytes 0 total_cache_reclaims 0"
    );
    assert_eq!(
        trace_line(
            &Event::ReuseMiss {
                request_bytes: 1,
                idle_before: 2,
                reserved_before: 3,
                grown_bytes: 4,
                modelled_idle: Histogram {
                    sizes: vec![(8, 2), (5, 1)],
                    other_blocks: 3,
                    other_bytes: 6,
                },
                cached_idle: Histogram {
                    sizes: vec![(9, 1)],
                    other_blocks: 0,
                    other_bytes: 0,
                },
            },
            &Snapshot::default()
        ),
        "tenferro-gpu: TENFERRO_CUDA_POOL_TRACE reuse miss request_bytes 1 idle_before 2 \
         reserved_before 3 grown_bytes 4 modelled_idle_blocks 8x2,5x1 other_blocks 3 \
         other_bytes 6 cached_workspace_blocks 9x1 other_blocks 0 other_bytes 0 total_retries 0 \
         total_retry_failures 0 total_retry_trimmed_bytes 0 total_reuse_misses 0 \
         total_cache_hits 0 total_cache_misses 0 total_cache_evicted_bytes 0 \
         total_cache_reclaims 0"
    );
}

/// The engine and its runtime on device 0.
fn device_runtime() -> (crate::cuda::CudaEngine, crate::cuda::CudaRuntime) {
    use crate::cuda::{gpu_available, CudaDeviceId, CudaEngine};

    assert!(
        gpu_available(),
        "the pool-reuse device test needs a CUDA device"
    );
    let engine = CudaEngine::open(CudaDeviceId::from_ordinal(0)).expect("open the engine");
    let runtime = engine.runtime().clone();
    (engine, runtime)
}

/// Allocate `bytes` from `runtime`'s pool through [`crate::cuda::CudaRuntime::pool_allocate`].
fn device_alloc(
    runtime: &crate::cuda::CudaRuntime,
    bytes: usize,
) -> t4a_cuda_runtime::Result<t4a_cuda_runtime::Buffer> {
    let mut guard = runtime.submit();
    runtime.pool_allocate(&mut guard, bytes, |pool| pool.alloc_zeroed(bytes, 256))
}

/// A real pool and a failed first attempt: the retry synchronizes, trims the idle block the
/// pool kept to zero, reports it, and gets the memory. The failure is injected, so the test
/// does not fill the device and can run beside other device tests.
///
/// This is the device test of the retry. A test that provoked a real driver out-of-memory
/// (free three fifths of the device into the pool, then ask for four fifths) was removed: on
/// the CI device the driver served that request on the first attempt, releasing the idle
/// pooled block itself, so whether a real out-of-memory reaches the retry depends on the
/// driver and cannot be relied on.
#[test]
#[ignore = "requires CUDA"]
fn an_injected_out_of_memory_is_retried_against_the_real_pool() {
    let (_engine, runtime) = device_runtime();
    let held = 64 << 20;
    drop(device_alloc(&runtime, held).expect("an idle block to trim"));
    runtime
        .synchronize()
        .expect("the idle block's free completes");
    let before = runtime.pool_reuse_stats();
    super::inject_out_of_memory(1);
    let buffer = device_alloc(&runtime, 1 << 20).expect("the retry gets the memory");
    let after = runtime.pool_reuse_stats();
    assert_eq!(after.retries - before.retries, 1);
    assert_eq!(after.retry_failures, before.retry_failures);
    assert!(
        after.retry_trimmed_bytes - before.retry_trimmed_bytes >= held as u64,
        "the trim returned the idle block: {after:?}"
    );
    drop(buffer);
}

/// A workspace block returned to the cache serves the next workspace of more than half its
/// size without the pool growing, a request of half its size or less is not served from it,
/// and an explicit trim hands it back to the driver.
#[test]
#[ignore = "requires CUDA"]
fn a_cached_workspace_block_serves_the_next_workspace_without_growing_the_pool() {
    let (_engine, runtime) = device_runtime();
    runtime.trim_pool(0).expect("start from an empty pool");
    let block = 64 << 20;
    runtime.return_cached_workspace(device_alloc(&runtime, block).expect("a workspace"));
    assert_eq!(runtime.cached_workspace_bytes(), block as u64);
    let reserved = runtime.stats().pool_reserved_bytes;
    let before = runtime.pool_reuse_stats();

    assert!(runtime.take_cached_workspace((block / 2) as u64).is_none());
    let again = runtime
        .take_cached_workspace((block / 2 + 1) as u64)
        .expect("the cached block serves it");
    assert_eq!(again.len(), block);
    assert_eq!(runtime.stats().pool_reserved_bytes, reserved);
    let after = runtime.pool_reuse_stats();
    assert_eq!(after.cache_hits - before.cache_hits, 1);
    assert_eq!(after.cache_misses - before.cache_misses, 1);

    runtime.return_cached_workspace(again);
    runtime.trim_pool(0).expect("hand the device back");
    assert_eq!(runtime.cached_workspace_bytes(), 0);
    assert!(runtime.pool_reuse_stats().cache_evicted_bytes >= block as u64);
}
