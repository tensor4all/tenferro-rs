//! The out-of-memory retry and the reuse-miss trim, against a fake pool and a device (#2998).

use std::cell::RefCell;
use std::rc::Rc;

use super::{allocate, trace_line, Counters, Event, Pool, Snapshot};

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
/// served by the smallest idle block that holds it and otherwise reserves a new block of
/// exactly its size; blocks are never merged or split.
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
            .min_by_key(|(_, b)| b.bytes)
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

    fn reserved(&self) -> u64 {
        self.0.borrow().reserved()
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

/// Run [`allocate`] on the fake pool, collecting the reported events.
fn run(
    pool: &mut FakePool,
    bytes: u64,
    counters: &Counters,
    events: &mut Vec<Event>,
) -> t4a_cuda_runtime::Result<FakeBuffer> {
    allocate(
        pool,
        bytes as usize,
        counters,
        |event| events.push(*event),
        |pool| pool.alloc(bytes),
    )
}

/// The #3010 A100 trace at contractions 117 and 118, replayed: three 8 GiB blocks and
/// 1.16 GiB of small ones reserved, one 8 GiB block live. The 8 GiB output reuses an idle
/// block; the 8 GiB + 64 MiB workspace fits no idle block although 9.4 GB is idle, so the pool
/// grows (the miss); the trim then hands the stranded idle blocks back, and the pool ends no
/// larger than before the step instead of 8,657,043,456 bytes larger.
#[test]
fn a_workspace_no_idle_block_holds_trims_the_stranded_blocks_back() {
    let small = 1_241_513_984;
    let mut pool = FakePool::new(80 * GIB)
        .with_idle(8 * GIB)
        .with_idle(8 * GIB)
        .with_idle(8 * GIB)
        .with_idle(small);
    let input = pool.alloc(8 * GIB).expect("the input takes an idle block");
    let reserved_before_step = pool.reserved();
    assert_eq!(
        reserved_before_step, 27_011_317_760,
        "contraction 117's reserved bytes"
    );
    let counters = Counters::default();
    let mut events = Vec::new();

    let output = run(&mut pool, 8 * GIB, &counters, &mut events).expect("output");
    assert!(events.is_empty(), "the output reuses an idle 8 GiB block");
    let workspace_bytes = 8 * GIB + 64 * MIB;
    let workspace = run(&mut pool, workspace_bytes, &counters, &mut events).expect("workspace");

    assert_eq!(
        events,
        vec![Event::ReuseMiss {
            bytes: workspace_bytes,
            idle_before: 8 * GIB + small,
            reserved_before: reserved_before_step,
            grown_bytes: 8_657_043_456,
            trimmed_bytes: 8 * GIB + small,
            synchronized: false,
        }]
    );
    assert!(pool.reserved() <= reserved_before_step);
    assert_eq!(pool.reserved(), 16 * GIB + workspace_bytes);

    // The next step of the same shape finds a block for each request: no event, no trim.
    drop((workspace, output));
    let trims = pool.0.borrow().trims.len();
    let output = run(&mut pool, 8 * GIB, &counters, &mut events).expect("output again");
    let workspace =
        run(&mut pool, workspace_bytes, &counters, &mut events).expect("workspace again");
    assert_eq!(events.len(), 1);
    assert_eq!(pool.0.borrow().trims.len(), trims);
    assert_eq!(pool.0.borrow().synchronizations, 0);
    drop((input, output, workspace));
    assert_eq!(
        counters.snapshot(),
        Snapshot {
            reuse_misses: 1,
            reuse_trimmed_bytes: 8 * GIB + small,
            ..Snapshot::default()
        }
    );
}

/// A request an idle block holds, and a growth the idle bytes could not have covered, are
/// not misses: neither trims nor synchronizes.
#[test]
fn a_served_request_and_a_growth_beyond_the_idle_bytes_trim_nothing() {
    let mut pool = FakePool::new(80 * GIB).with_idle(4 * GIB);
    let counters = Counters::default();
    let mut events = Vec::new();
    let served = run(&mut pool, 3 * GIB, &counters, &mut events).expect("served");
    let grown = run(&mut pool, 2 * GIB, &counters, &mut events).expect("grown");
    assert!(events.is_empty());
    assert!(pool.0.borrow().trims.is_empty());
    assert_eq!(pool.0.borrow().synchronizations, 0);
    assert_eq!(pool.reserved(), 6 * GIB);
    drop((served, grown));
}

/// Stranded blocks whose frees are still outstanding survive the first trim; the miss then
/// synchronizes once and trims again.
#[test]
fn a_miss_whose_stranded_frees_are_outstanding_synchronizes_once() {
    let mut pool = FakePool::new(80 * GIB);
    let a = pool.alloc(4 * GIB).expect("a");
    let b = pool.alloc(4 * GIB).expect("b");
    drop((a, b));
    let counters = Counters::default();
    let mut events = Vec::new();
    let big = run(&mut pool, 6 * GIB, &counters, &mut events).expect("big");
    assert_eq!(
        events,
        vec![Event::ReuseMiss {
            bytes: 6 * GIB,
            idle_before: 8 * GIB,
            reserved_before: 8 * GIB,
            grown_bytes: 6 * GIB,
            trimmed_bytes: 8 * GIB,
            synchronized: true,
        }]
    );
    assert_eq!(pool.0.borrow().synchronizations, 1);
    assert_eq!(pool.0.borrow().trims, vec![(8 * GIB) as usize; 2]);
    assert_eq!(pool.reserved(), 6 * GIB);
    assert_eq!(counters.snapshot().synchronizations, 1);
    drop(big);
}

/// Out of memory with idle blocks the request does not fit: synchronize, trim to zero, and
/// the one retry gets the memory the trim returned.
#[test]
fn an_out_of_memory_request_is_retried_once_after_a_trim_to_zero() {
    let mut pool = FakePool::new(10 * GIB).with_idle(6 * GIB);
    let counters = Counters::default();
    let mut events = Vec::new();
    let buffer = run(&mut pool, 8 * GIB, &counters, &mut events).expect("the retry fits");
    assert_eq!(
        events,
        vec![Event::Retry {
            bytes: 8 * GIB,
            retries: 1,
            trimmed_bytes: 6 * GIB,
            succeeded: true,
        }]
    );
    assert_eq!(pool.attempts(), 2);
    assert_eq!(pool.0.borrow().synchronizations, 1);
    assert_eq!(pool.0.borrow().trims, vec![0]);
    assert_eq!(pool.reserved(), 8 * GIB);
    assert_eq!(
        counters.snapshot(),
        Snapshot {
            retries: 1,
            retry_trimmed_bytes: 6 * GIB,
            synchronizations: 1,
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
    let result: t4a_cuda_runtime::Result<()> = allocate(
        &mut pool,
        8,
        &counters,
        |event| events.push(*event),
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
    assert!(events.is_empty());
    assert!(pool.0.borrow().trims.is_empty());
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
        reuse_trimmed_bytes: 5,
        synchronizations: 6,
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
         total_reuse_misses 4 total_reuse_trimmed_bytes 5 total_synchronizations 6"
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
         total_retry_trimmed_bytes 0 total_reuse_misses 0 total_reuse_trimmed_bytes 0 \
         total_synchronizations 0"
    );
    assert_eq!(
        trace_line(
            &Event::ReuseMiss {
                bytes: 1,
                idle_before: 2,
                reserved_before: 3,
                grown_bytes: 4,
                trimmed_bytes: 5,
                synchronized: false,
            },
            &Snapshot::default()
        ),
        "tenferro-gpu: TENFERRO_CUDA_POOL_TRACE reuse miss bytes 1 idle_before 2 \
         reserved_before 3 grown_bytes 4 trimmed_bytes 5 synchronized false total_retries 0 \
         total_retry_failures 0 total_retry_trimmed_bytes 0 total_reuse_misses 0 \
         total_reuse_trimmed_bytes 0 total_synchronizations 0"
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

/// The device's free memory, read through the trace's counters.
fn device_free(runtime: &crate::cuda::CudaRuntime) -> u64 {
    crate::cuda::pool_trace::counters(runtime)
        .device_free_bytes
        .expect("cuMemGetInfo answers on the test device")
}

/// A real pool and a failed first attempt: the retry synchronizes, trims the idle block the
/// pool kept to zero, reports it, and gets the memory. The failure is injected, so the test
/// does not fill the device and can run beside other device tests.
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

/// A real out-of-memory: a block of three fifths of the free device is freed into the pool,
/// which keeps it; a request of four fifths fits neither that block nor the rest of the
/// device, so the driver refuses it, and the retry after the trim to zero gets it. This test
/// takes most of the device; the CUDA device lane runs one test at a time
/// (`scripts/ci/gpu_test_partition.py`, `-j 1`).
#[test]
#[ignore = "requires CUDA"]
fn a_real_out_of_memory_is_retried_once_after_the_pool_trims_to_zero() {
    let (_engine, runtime) = device_runtime();
    runtime.trim_pool(0).expect("start from an empty pool");
    let free = device_free(&runtime);
    let held = (free / 5 * 3) as usize;
    let asked = (free / 5 * 4) as usize;
    drop(device_alloc(&runtime, held).expect("three fifths of the free device"));
    runtime
        .synchronize()
        .expect("the held block's free completes");
    let before = runtime.pool_reuse_stats();
    let buffer = device_alloc(&runtime, asked).expect("the retry gets four fifths");
    let after = runtime.pool_reuse_stats();
    assert_eq!(
        after.retries - before.retries,
        1,
        "exactly one retry: {after:?}"
    );
    assert_eq!(after.retry_failures, before.retry_failures);
    assert!(after.retry_trimmed_bytes - before.retry_trimmed_bytes >= held as u64);
    drop(buffer);
    runtime.trim_pool(0).expect("hand the device back");
}

/// The cause on the device: two idle blocks of a fifth of the free device each, then a
/// request of three tenths. Their idle bytes cover it and neither block holds it; the pool
/// must end no larger than before the request, whether the driver reused the blocks or the
/// miss trimmed them. Like the test above, it takes most of the device.
#[test]
#[ignore = "requires CUDA"]
fn a_request_the_idle_bytes_cover_does_not_leave_the_pool_larger() {
    let (_engine, runtime) = device_runtime();
    runtime.trim_pool(0).expect("start from an empty pool");
    let block = (device_free(&runtime) / 5) as usize;
    let a = device_alloc(&runtime, block).expect("a");
    let b = device_alloc(&runtime, block).expect("b");
    drop((a, b));
    runtime.synchronize().expect("both frees complete");
    let reserved_before = runtime.stats().pool_reserved_bytes;
    let before = runtime.pool_reuse_stats();
    let wide = device_alloc(&runtime, block / 2 * 3).expect("three tenths");
    let reserved_after = runtime.stats().pool_reserved_bytes;
    let after = runtime.pool_reuse_stats();
    assert!(
        reserved_after <= reserved_before,
        "reserved {reserved_before} -> {reserved_after}, misses {}",
        after.reuse_misses - before.reuse_misses
    );
    drop(wide);
    runtime.trim_pool(0).expect("hand the device back");
}
