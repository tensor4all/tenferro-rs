//! The workspace limit and the per-call workspace, without a device (#2998).

use std::cell::RefCell;
use std::rc::Rc;

use super::{
    available_bytes, available_bytes_after_reserve, call_bytes, plan_limit, run_with_workspace,
    run_with_workspace_then_output, trace_line, Fallback, FallbackLog, Limit, WorkspacePool,
};
use crate::cuda::pool_trace::Counters;

/// What happened to the fake pool, in order: the stream order of a real pool's calls.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Event {
    /// Block `id` of `bytes` was borrowed.
    Take { id: usize, bytes: u64 },
    /// The launch ran against block `id` (`None` for a null workspace).
    Launch { id: Option<usize>, bytes: u64 },
    /// Block `id` went back to the pool.
    Release { id: usize },
}

/// A pool of blocks that serves a request from the smallest released block that holds it, and
/// otherwise reserves a new one; it hands out `shortfall` bytes less than asked when set.
struct FakePool {
    events: Rc<RefCell<Vec<Event>>>,
    blocks: Rc<RefCell<Vec<(u64, bool)>>>,
    shortfall: u64,
}

struct FakeBuffer {
    id: usize,
    bytes: u64,
    events: Rc<RefCell<Vec<Event>>>,
    blocks: Rc<RefCell<Vec<(u64, bool)>>>,
}

impl Drop for FakeBuffer {
    fn drop(&mut self) {
        self.blocks.borrow_mut()[self.id].1 = false;
        self.events
            .borrow_mut()
            .push(Event::Release { id: self.id });
    }
}

impl FakePool {
    fn new() -> Self {
        FakePool {
            events: Rc::default(),
            blocks: Rc::default(),
            shortfall: 0,
        }
    }

    fn events(&self) -> Vec<Event> {
        self.events.borrow().clone()
    }

    /// Blocks the pool has reserved, in use or not.
    fn reserved_blocks(&self) -> usize {
        self.blocks.borrow().len()
    }

    /// Blocks currently borrowed.
    fn blocks_in_use(&self) -> usize {
        self.blocks
            .borrow()
            .iter()
            .filter(|(_, used)| *used)
            .count()
    }
}

impl WorkspacePool for FakePool {
    type Buffer = FakeBuffer;
    type Error = String;

    fn take(&mut self, bytes: u64) -> Result<FakeBuffer, String> {
        assert!(bytes > 0, "a zero limit must not borrow");
        let id = {
            let mut blocks = self.blocks.borrow_mut();
            let reuse = blocks
                .iter()
                .enumerate()
                .filter(|(_, (size, used))| !used && *size >= bytes)
                .min_by_key(|(_, (size, _))| *size)
                .map(|(id, _)| id);
            let id = reuse.unwrap_or_else(|| {
                blocks.push((bytes, false));
                blocks.len() - 1
            });
            blocks[id].1 = true;
            id
        };
        self.events.borrow_mut().push(Event::Take { id, bytes });
        Ok(FakeBuffer {
            id,
            bytes: bytes - self.shortfall,
            events: Rc::clone(&self.events),
            blocks: Rc::clone(&self.blocks),
        })
    }

    fn len(buffer: &FakeBuffer) -> u64 {
        buffer.bytes
    }

    fn too_small(needed: u64, got: u64) -> String {
        format!("needed {needed}, got {got}")
    }
}

/// One call against `pool` with a launch that records what it ran against.
fn call(pool: &mut FakePool, bytes: u64, fail: bool) -> Result<u64, String> {
    let events = Rc::clone(&pool.events);
    run_with_workspace(pool, bytes, |buffer| {
        let (id, len) = buffer.map_or((None, 0), |buffer| (Some(buffer.id), buffer.bytes));
        events.borrow_mut().push(Event::Launch { id, bytes: len });
        if fail {
            Err("launch refused".to_owned())
        } else {
            Ok(len)
        }
    })
}

#[test]
fn a_call_borrows_runs_and_releases_in_that_order_and_keeps_nothing() {
    let mut pool = FakePool::new();
    assert_eq!(call(&mut pool, 4096, false), Ok(4096));
    assert_eq!(
        pool.events(),
        vec![
            Event::Take { id: 0, bytes: 4096 },
            Event::Launch {
                id: Some(0),
                bytes: 4096
            },
            Event::Release { id: 0 },
        ]
    );
    assert_eq!(pool.blocks_in_use(), 0);
}

#[test]
fn a_released_workspace_serves_the_next_call_without_a_new_reservation() {
    let mut pool = FakePool::new();
    assert_eq!(call(&mut pool, 8192, false), Ok(8192));
    // The next call, smaller or the same, gets the block the first one gave back.
    assert_eq!(call(&mut pool, 8192, false), Ok(8192));
    assert_eq!(call(&mut pool, 1024, false), Ok(1024));
    assert_eq!(pool.reserved_blocks(), 1);
    assert_eq!(
        pool.events()
            .iter()
            .filter_map(|event| match event {
                Event::Take { id, .. } => Some(*id),
                _ => None,
            })
            .collect::<Vec<_>>(),
        vec![0, 0, 0]
    );
    assert_eq!(pool.blocks_in_use(), 0);
}

#[test]
fn a_failed_launch_still_gives_its_workspace_back() {
    let mut pool = FakePool::new();
    assert_eq!(
        call(&mut pool, 2048, true),
        Err("launch refused".to_owned())
    );
    assert_eq!(pool.events().last(), Some(&Event::Release { id: 0 }));
    assert_eq!(pool.blocks_in_use(), 0);
}

#[test]
fn a_launch_never_runs_against_less_than_the_plans_limit() {
    let mut pool = FakePool::new();
    pool.shortfall = 1;
    assert_eq!(
        call(&mut pool, 4096, false),
        Err("needed 4096, got 4095".to_owned())
    );
    // Borrowed and returned, never launched.
    assert_eq!(
        pool.events(),
        vec![Event::Take { id: 0, bytes: 4096 }, Event::Release { id: 0 }]
    );
}

#[test]
fn a_zero_limit_runs_against_a_null_workspace_without_borrowing() {
    let mut pool = FakePool::new();
    assert_eq!(call(&mut pool, 0, false), Ok(0));
    assert_eq!(pool.events(), vec![Event::Launch { id: None, bytes: 0 }]);
    assert_eq!(pool.reserved_blocks(), 0);
}

/// `minimum` for a test: answers `bytes` and counts how often it was asked.
fn minimum_of(bytes: u64, asked: &RefCell<u32>) -> impl FnOnce() -> Result<u64, String> + '_ {
    move || {
        *asked.borrow_mut() += 1;
        Ok(bytes)
    }
}

#[test]
fn a_recommendation_that_fits_is_the_limit_and_the_minimum_is_not_asked() {
    let asked = RefCell::new(0);
    for (recommended, available) in [
        (0, Some(0)),
        (4096, Some(4096)),
        (4096, Some(1 << 40)),
        // Unknown device memory: nothing to bound by, so the recommendation stands.
        (1 << 40, None),
    ] {
        assert_eq!(
            plan_limit(Ok(recommended), minimum_of(512, &asked), available),
            Ok(Limit {
                bytes: recommended,
                minimum: None,
                fallback: None
            }),
            "recommended {recommended} available {available:?}"
        );
    }
    assert_eq!(*asked.borrow(), 0);
}

#[test]
fn without_a_recommendation_the_limit_is_the_minimum_and_says_why() {
    let asked = RefCell::new(0);
    let limit = plan_limit(
        Err("CUTENSOR_STATUS_NOT_SUPPORTED".to_owned()),
        minimum_of(512, &asked),
        Some(1 << 40),
    );
    assert_eq!(
        limit,
        Ok(Limit {
            bytes: 512,
            minimum: Some(512),
            fallback: Some(Fallback::NoRecommendation {
                detail: "CUTENSOR_STATUS_NOT_SUPPORTED".to_owned()
            }),
        })
    );
    assert_eq!(*asked.borrow(), 1);
}

#[test]
fn without_a_recommendation_or_a_minimum_the_plan_is_refused() {
    let limit = plan_limit::<String>(
        Err("refused".to_owned()),
        || Err("minimum refused".to_owned()),
        Some(1 << 40),
    );
    assert_eq!(limit, Err("minimum refused".to_owned()));
}

#[test]
fn a_recommendation_above_the_available_memory_takes_what_is_available_but_never_under_the_minimum()
{
    let asked = RefCell::new(0);
    let exceeds = |recommended, available| {
        Some(Fallback::RecommendationExceedsAvailable {
            recommended,
            available,
        })
    };
    // Available memory between the minimum and the recommendation is the limit.
    assert_eq!(
        plan_limit(Ok(10_000), minimum_of(1_000, &asked), Some(6_000)),
        Ok(Limit {
            bytes: 6_000,
            minimum: Some(1_000),
            fallback: exceeds(10_000, 6_000),
        })
    );
    // Less available than the minimum: the minimum, the least a plan can be created with.
    assert_eq!(
        plan_limit(Ok(10_000), minimum_of(1_000, &asked), Some(500)),
        Ok(Limit {
            bytes: 1_000,
            minimum: Some(1_000),
            fallback: exceeds(10_000, 500),
        })
    );
    // One byte short of the recommendation already falls back.
    assert_eq!(
        plan_limit(Ok(10_000), minimum_of(1_000, &asked), Some(9_999)),
        Ok(Limit {
            bytes: 9_999,
            minimum: Some(1_000),
            fallback: exceeds(10_000, 9_999),
        })
    );
    // A minimum the library reports above its own recommendation never grows the limit past it.
    assert_eq!(
        plan_limit(Ok(10_000), minimum_of(20_000, &asked), Some(500)),
        Ok(Limit {
            bytes: 10_000,
            minimum: Some(20_000),
            fallback: exceeds(10_000, 500),
        })
    );
    assert_eq!(*asked.borrow(), 4);
}

#[test]
fn the_available_memory_is_the_pools_idle_bytes_plus_the_devices_free_bytes() {
    let counters = |reserved, used, device_free| Counters {
        reserved_bytes: reserved,
        used_bytes: used,
        device_free_bytes: device_free,
        device_total_bytes: Some(1 << 40),
    };
    assert_eq!(
        available_bytes(&counters(1_000, 300, Some(5_000))),
        Some(5_700)
    );
    assert_eq!(available_bytes(&counters(0, 0, Some(5_000))), Some(5_000));
    // Used above reserved cannot happen; it counts no idle bytes rather than wrapping.
    assert_eq!(
        available_bytes(&counters(100, 300, Some(5_000))),
        Some(5_000)
    );
    // An unreadable device leaves the amount unknown.
    assert_eq!(available_bytes(&counters(1_000, 300, None)), None);
}

#[test]
fn available_bytes_after_reserve_subtracts_deferred_output_bytes() {
    let counters = Counters {
        reserved_bytes: 20_000,
        used_bytes: 8_000,
        device_free_bytes: Some(50_000),
        device_total_bytes: Some(80_000),
    };
    // idle = 12_000, device_free = 50_000 => available = 62_000.
    assert_eq!(available_bytes_after_reserve(&counters, 0), Some(62_000));
    assert_eq!(
        available_bytes_after_reserve(&counters, 8_000),
        Some(54_000)
    );
    assert_eq!(available_bytes_after_reserve(&counters, 100_000), Some(0));

    let unknown_device = Counters {
        device_free_bytes: None,
        ..counters
    };
    assert_eq!(available_bytes_after_reserve(&unknown_device, 8_000), None);
}

#[test]
fn each_fallback_is_counted_under_its_condition_and_a_plain_plan_is_not() {
    let mut log = FallbackLog::default();
    let plain = Limit {
        bytes: 4096,
        minimum: None,
        fallback: None,
    };
    log.record(&plain);
    assert_eq!(log, FallbackLog::default());
    let none = Limit {
        bytes: 512,
        minimum: Some(512),
        fallback: Some(Fallback::NoRecommendation {
            detail: "refused".to_owned(),
        }),
    };
    let short = Limit {
        bytes: 6_000,
        minimum: Some(1_000),
        fallback: Some(Fallback::RecommendationExceedsAvailable {
            recommended: 10_000,
            available: 6_000,
        }),
    };
    log.record(&none);
    log.record(&short);
    log.record(&short);
    assert_eq!(
        log,
        FallbackLog {
            no_recommendation: 1,
            recommendation_exceeds_available: 2,
            last: short.fallback.clone(),
        }
    );
}

#[test]
fn the_trace_line_names_the_variable_the_condition_and_every_number() {
    let none = Limit {
        bytes: 512,
        minimum: Some(512),
        fallback: Some(Fallback::NoRecommendation {
            detail: "cutensorEstimateWorkspaceSize returned CUTENSOR_STATUS_NOT_SUPPORTED"
                .to_owned(),
        }),
    };
    assert_eq!(
        trace_line(3, &none),
        "tenferro-gpu: TENFERRO_CUDA_POOL_TRACE workspace fallback at plan 3: reason \
         no_recommendation detail \"cutensorEstimateWorkspaceSize returned \
         CUTENSOR_STATUS_NOT_SUPPORTED\" minimum_bytes 512 limit_bytes 512"
    );
    let short = Limit {
        bytes: 6_000,
        minimum: Some(1_000),
        fallback: Some(Fallback::RecommendationExceedsAvailable {
            recommended: 10_000,
            available: 6_000,
        }),
    };
    assert_eq!(
        trace_line(0, &short),
        "tenferro-gpu: TENFERRO_CUDA_POOL_TRACE workspace fallback at plan 0: reason \
         recommendation_exceeds_available recommended_bytes 10000 available_bytes 6000 \
         minimum_bytes 1000 limit_bytes 6000"
    );
    // A plan that got its recommendation prints nothing.
    let plain = Limit {
        bytes: 4096,
        minimum: None,
        fallback: None,
    };
    assert_eq!(trace_line(1, &plain), "");
}

/// The #3030 A100 spike's largest plan: limit (the `CUTENSOR_WORKSPACE_DEFAULT` estimate) and
/// the created plan's `CUTENSOR_PLAN_REQUIRED_WORKSPACE`.
const SPIKE_LIMIT: u64 = 8_656_076_992;
const SPIKE_REQUIRED: u64 = 8_589_967_360;

#[test]
fn a_call_borrows_the_plans_reported_requirement_instead_of_the_estimated_limit() {
    // The spike's largest plan: the call borrows 8 GiB + 32 KiB, not the estimate's ~8 GiB + 63 MiB.
    assert_eq!(call_bytes(SPIKE_LIMIT, Ok(SPIKE_REQUIRED)), SPIKE_REQUIRED);
    assert_eq!(
        SPIKE_LIMIT - call_bytes(SPIKE_LIMIT, Ok(SPIKE_REQUIRED)),
        66_109_632
    );
    // A requirement equal to the limit, and a plan that needs no workspace at all (the call
    // then runs against a null workspace without borrowing).
    assert_eq!(call_bytes(4096, Ok(4096)), 4096);
    assert_eq!(call_bytes(4096, Ok(0)), 0);
}

#[test]
fn a_reported_requirement_above_the_limit_is_not_cut_to_the_limit() {
    // Not expected from the library, but a plan run against less than it needs is undefined;
    // the reported requirement wins.
    assert_eq!(call_bytes(4096, Ok(8192)), 8192);
}

#[test]
fn without_a_reported_requirement_a_call_borrows_the_limit() {
    assert_eq!(
        call_bytes(SPIKE_LIMIT, Err("CUTENSOR_STATUS_NOT_SUPPORTED".to_owned())),
        SPIKE_LIMIT
    );
    assert_eq!(call_bytes(0, Err("refused".to_owned())), 0);
}

#[test]
fn the_requirement_is_what_the_launch_runs_against_and_what_the_pool_hands_out() {
    // The plan limit stays the estimate; what reaches the pool and the launch is the requirement.
    let mut pool = FakePool::new();
    let limit = plan_limit(Ok(SPIKE_LIMIT), || Ok::<u64, String>(0), None)
        .expect("the estimate is the limit");
    assert_eq!(limit.bytes, SPIKE_LIMIT);
    let bytes = call_bytes(limit.bytes, Ok(SPIKE_REQUIRED));
    assert_eq!(call(&mut pool, bytes, false), Ok(SPIKE_REQUIRED));
    assert_eq!(
        pool.events(),
        vec![
            Event::Take {
                id: 0,
                bytes: SPIKE_REQUIRED
            },
            Event::Launch {
                id: Some(0),
                bytes: SPIKE_REQUIRED
            },
            Event::Release { id: 0 },
        ]
    );
}

const KIB: u64 = 1 << 10;
const MIB: u64 = 1 << 20;
const GIB: u64 = 1 << 30;
const TENSOR_8G: u64 = 8 * GIB;
/// `CUTENSOR_PLAN_REQUIRED_WORKSPACE` from the #3030 n30m14 step-159 contraction: `8 GiB + 32 KiB`.
const CUTENSOR_WS_8G: u64 = TENSOR_8G + 32 * KIB;
const SMALL_WS: u64 = 32 * MIB;
const LARGE_PAGE: u64 = 20 * MIB;
const MIN_SPLIT: u64 = 512;
const A100_RESERVE: u64 = 90 * GIB;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AllocRole {
    Workspace,
    Output,
    Auxiliary,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OrderEvent {
    Alloc { role: AllocRole, bytes: u64 },
    Launch { workspace: Option<u64>, output: u64 },
    Free { role: AllocRole, bytes: u64 },
}

#[derive(Debug, Clone, Copy)]
struct SegmentBlock {
    offset: u64,
    size: u64,
    allocated: bool,
}

struct SegmentState {
    va_reserve: u64,
    mapped_bytes: u64,
    segment_expansions: usize,
    blocks: Vec<SegmentBlock>,
    events: Vec<OrderEvent>,
    shortfall: u64,
}

impl SegmentState {
    fn new(va_reserve: u64) -> Self {
        Self {
            va_reserve,
            mapped_bytes: 0,
            segment_expansions: 0,
            blocks: Vec::new(),
            events: Vec::new(),
            shortfall: 0,
        }
    }

    fn round_up(bytes: u64, align: u64) -> u64 {
        let rem = bytes % align;
        if rem == 0 {
            bytes
        } else {
            bytes + (align - rem)
        }
    }

    fn expandable_size(&self, index: usize) -> u64 {
        let block = self.blocks[index];
        if index + 1 == self.blocks.len() {
            block.size + self.va_reserve.saturating_sub(self.mapped_bytes)
        } else {
            block.size
        }
    }

    fn split_and_take(&mut self, index: usize, req: u64) -> u64 {
        let block = self.blocks[index];
        let remaining = block.size - req;
        self.blocks[index].allocated = true;
        if remaining >= MIN_SPLIT {
            self.blocks[index].size = req;
            self.blocks.insert(
                index + 1,
                SegmentBlock {
                    offset: block.offset + req,
                    size: remaining,
                    allocated: false,
                },
            );
        }
        block.offset
    }

    fn alloc(&mut self, role: AllocRole, bytes: u64) -> Result<(u64, u64), String> {
        let req = Self::round_up(bytes.max(MIN_SPLIT), MIN_SPLIT);
        // Best-fit over free blocks with PyTorch's `expandable_size` walk: prefer a bounded block
        // over a smaller expandable tail so the tail stays contiguous for growth.
        let mut candidates: Vec<usize> = self
            .blocks
            .iter()
            .enumerate()
            .filter(|(_, b)| !b.allocated && b.size >= req)
            .map(|(idx, _)| idx)
            .collect();
        candidates.sort_by_key(|&idx| (self.blocks[idx].size, self.blocks[idx].offset));
        let picked = if candidates.is_empty() {
            None
        } else {
            let mut cur = candidates[0];
            for &next in &candidates[1..] {
                if self.expandable_size(next) < self.expandable_size(cur) {
                    cur = next;
                } else {
                    break;
                }
            }
            Some(cur)
        };
        let offset = if let Some(idx) = picked {
            self.split_and_take(idx, req)
        } else {
            // No existing free block fits: extend the expandable tail in 20 MiB large pages.
            let tail_free = self
                .blocks
                .last()
                .filter(|b| !b.allocated)
                .map_or(0, |b| b.size);
            let need = req - tail_free;
            let add_pages = Self::round_up(need, LARGE_PAGE);
            assert!(
                self.mapped_bytes + add_pages <= self.va_reserve,
                "simulated segment reserve exceeded"
            );
            self.mapped_bytes += add_pages;
            self.segment_expansions += 1;
            let idx = if self.blocks.last().is_some_and(|b| !b.allocated) {
                let last = self.blocks.len() - 1;
                self.blocks[last].size += add_pages;
                last
            } else {
                let offset = self.mapped_bytes - add_pages;
                self.blocks.push(SegmentBlock {
                    offset,
                    size: add_pages,
                    allocated: false,
                });
                self.blocks.len() - 1
            };
            self.split_and_take(idx, req)
        };
        self.events.push(OrderEvent::Alloc { role, bytes });
        Ok((offset, bytes))
    }

    fn free(&mut self, role: AllocRole, offset: u64, bytes: u64) {
        let idx = self
            .blocks
            .iter()
            .position(|b| b.offset == offset && b.allocated)
            .expect("allocated block must exist");
        self.blocks[idx].allocated = false;
        self.events.push(OrderEvent::Free { role, bytes });
        if idx + 1 < self.blocks.len() && !self.blocks[idx + 1].allocated {
            let next_size = self.blocks.remove(idx + 1).size;
            self.blocks[idx].size += next_size;
        }
        if idx > 0 && !self.blocks[idx - 1].allocated {
            let cur_size = self.blocks.remove(idx).size;
            self.blocks[idx - 1].size += cur_size;
        }
    }

    fn live_allocations(&self) -> usize {
        self.blocks.iter().filter(|b| b.allocated).count()
    }
}

/// Host model of a single shared expandable-segment caching allocator (PyTorch /
/// `t4a-cuda-runtime::CachingAllocator` large-pool rules) that records allocation order and sizes
/// and implements [`WorkspacePool`] for [`run_with_workspace_then_output`].
#[derive(Clone)]
struct RecordingSegmentAllocator {
    state: Rc<RefCell<SegmentState>>,
}

struct SegmentHandle {
    role: AllocRole,
    offset: u64,
    bytes: u64,
    reported_len: u64,
    state: Rc<RefCell<SegmentState>>,
}

impl Drop for SegmentHandle {
    fn drop(&mut self) {
        self.state
            .borrow_mut()
            .free(self.role, self.offset, self.bytes);
    }
}

impl RecordingSegmentAllocator {
    fn new(va_reserve: u64) -> Self {
        Self {
            state: Rc::new(RefCell::new(SegmentState::new(va_reserve))),
        }
    }

    fn alloc(&self, role: AllocRole, bytes: u64) -> Result<SegmentHandle, String> {
        let (offset, allocated) = self.state.borrow_mut().alloc(role, bytes)?;
        Ok(SegmentHandle {
            role,
            offset,
            bytes: allocated,
            reported_len: allocated,
            state: Rc::clone(&self.state),
        })
    }

    fn record_launch(&self, workspace: Option<&SegmentHandle>, output: &SegmentHandle) {
        self.state.borrow_mut().events.push(OrderEvent::Launch {
            workspace: workspace.map(|b| b.bytes),
            output: output.bytes,
        });
    }

    fn reserved_bytes(&self) -> u64 {
        self.state.borrow().mapped_bytes
    }

    fn segment_expansions(&self) -> usize {
        self.state.borrow().segment_expansions
    }

    fn live_allocations(&self) -> usize {
        self.state.borrow().live_allocations()
    }

    fn take_events(&self) -> Vec<OrderEvent> {
        std::mem::take(&mut self.state.borrow_mut().events)
    }

    fn set_shortfall(&self, shortfall: u64) {
        self.state.borrow_mut().shortfall = shortfall;
    }
}

impl WorkspacePool for RecordingSegmentAllocator {
    type Buffer = SegmentHandle;
    type Error = String;

    fn take(&mut self, bytes: u64) -> Result<SegmentHandle, String> {
        let mut handle = self.alloc(AllocRole::Workspace, bytes)?;
        let shortfall = self.state.borrow().shortfall;
        handle.reported_len = bytes.saturating_sub(shortfall);
        Ok(handle)
    }

    fn len(buffer: &SegmentHandle) -> u64 {
        buffer.reported_len
    }

    fn too_small(needed: u64, got: u64) -> String {
        format!("needed {needed}, got {got}")
    }
}

#[test]
fn workspace_is_borrowed_before_output_allocation_and_released_on_every_exit_path() {
    let mut alloc = RecordingSegmentAllocator::new(A100_RESERVE);
    let output_alloc = alloc.clone();
    let launch_alloc = alloc.clone();

    let output = run_with_workspace_then_output(
        &mut alloc,
        CUTENSOR_WS_8G,
        || output_alloc.alloc(AllocRole::Output, TENSOR_8G),
        |workspace, output| {
            launch_alloc.record_launch(workspace, output);
            Ok(())
        },
        |error| error,
    )
    .expect("workspace-first contraction should succeed");

    // Workspace (8 GiB + 32 KiB) is requested strictly before output (8 GiB), and released
    // immediately after the launch while the output stays live.
    assert_eq!(
        alloc.take_events(),
        vec![
            OrderEvent::Alloc {
                role: AllocRole::Workspace,
                bytes: CUTENSOR_WS_8G,
            },
            OrderEvent::Alloc {
                role: AllocRole::Output,
                bytes: TENSOR_8G,
            },
            OrderEvent::Launch {
                workspace: Some(CUTENSOR_WS_8G),
                output: TENSOR_8G,
            },
            OrderEvent::Free {
                role: AllocRole::Workspace,
                bytes: CUTENSOR_WS_8G,
            },
        ]
    );
    assert_eq!(alloc.live_allocations(), 1);
    drop(output);
    assert_eq!(alloc.live_allocations(), 0);
    alloc.take_events();

    // Error exit path 1: output allocation fails -> workspace is handed back and launch never runs.
    let err = run_with_workspace_then_output::<_, SegmentHandle, String>(
        &mut alloc,
        CUTENSOR_WS_8G,
        || Err("simulated output OOM".to_owned()),
        |_, _| unreachable!("launch must not run when output allocation fails"),
        |error| error,
    );
    assert_eq!(err.err().as_deref(), Some("simulated output OOM"));
    assert_eq!(alloc.live_allocations(), 0);
    assert_eq!(
        alloc.take_events(),
        vec![
            OrderEvent::Alloc {
                role: AllocRole::Workspace,
                bytes: CUTENSOR_WS_8G,
            },
            OrderEvent::Free {
                role: AllocRole::Workspace,
                bytes: CUTENSOR_WS_8G,
            },
        ]
    );

    // Error exit path 2: launch fails -> both output and workspace are released.
    let output_alloc = alloc.clone();
    let launch_alloc = alloc.clone();
    let err = run_with_workspace_then_output(
        &mut alloc,
        CUTENSOR_WS_8G,
        || output_alloc.alloc(AllocRole::Output, TENSOR_8G),
        |workspace, output| {
            launch_alloc.record_launch(workspace, output);
            Err("simulated cutensorContract failure".to_owned())
        },
        |error| error,
    );
    assert_eq!(
        err.err().as_deref(),
        Some("simulated cutensorContract failure")
    );
    assert_eq!(alloc.live_allocations(), 0);
    assert_eq!(
        alloc.take_events(),
        vec![
            OrderEvent::Alloc {
                role: AllocRole::Workspace,
                bytes: CUTENSOR_WS_8G,
            },
            OrderEvent::Alloc {
                role: AllocRole::Output,
                bytes: TENSOR_8G,
            },
            OrderEvent::Launch {
                workspace: Some(CUTENSOR_WS_8G),
                output: TENSOR_8G,
            },
            OrderEvent::Free {
                role: AllocRole::Output,
                bytes: TENSOR_8G,
            },
            OrderEvent::Free {
                role: AllocRole::Workspace,
                bytes: CUTENSOR_WS_8G,
            },
        ]
    );

    // Error exit path 3: undersized workspace -> workspace released, output never allocated.
    alloc.set_shortfall(1);
    let err = run_with_workspace_then_output::<_, SegmentHandle, String>(
        &mut alloc,
        CUTENSOR_WS_8G,
        || unreachable!("output must not be allocated when workspace is too small"),
        |_, _| unreachable!("launch must not run when workspace is too small"),
        |error| error,
    );
    assert_eq!(
        err.err().as_deref(),
        Some("needed 8589967360, got 8589967359")
    );
    assert_eq!(alloc.live_allocations(), 0);
    alloc.set_shortfall(0);
    alloc.take_events();

    // Zero workspace skips borrowing and still allocates output + runs launch with `None`.
    let output_alloc = alloc.clone();
    let launch_alloc = alloc.clone();
    let zero_out = run_with_workspace_then_output(
        &mut alloc,
        0,
        || output_alloc.alloc(AllocRole::Output, TENSOR_8G),
        |workspace, output| {
            launch_alloc.record_launch(workspace, output);
            Ok(())
        },
        |error| error,
    )
    .expect("zero-workspace contraction should succeed");
    assert_eq!(
        alloc.take_events(),
        vec![
            OrderEvent::Alloc {
                role: AllocRole::Output,
                bytes: TENSOR_8G,
            },
            OrderEvent::Launch {
                workspace: None,
                output: TENSOR_8G,
            },
        ]
    );
    drop(zero_out);
    assert_eq!(alloc.live_allocations(), 0);
}

#[test]
fn workspace_first_keeps_32kib_short_hole_and_n30m14_reserved_comparable_to_torch() {
    // Part 1: Direct 32 KiB-short hole scenario.
    // Lay out an exact 24,580 MiB (1,229 x 20 MiB) segment with:
    //   - [0 .. 4 MiB - 32 KiB]              pinned prologue
    //   - [4 MiB - 32 KiB .. 8 GiB + 4 MiB]  8 GiB + 32 KiB bounded free hole
    //   - [8 GiB + 4 MiB .. 16 GiB + 4 MiB]  8 GiB live input tensor
    //   - [16 GiB + 4 MiB .. 24 GiB + 4 MiB] 8 GiB expandable tail (32 KiB short of workspace!)
    let run_single_step_hole = |workspace_first: bool| -> (u64, usize, Vec<OrderEvent>) {
        let mut alloc = RecordingSegmentAllocator::new(A100_RESERVE);
        let _pin0 = alloc
            .alloc(AllocRole::Auxiliary, 4 * MIB - 32 * KIB)
            .unwrap();
        let hole = alloc.alloc(AllocRole::Auxiliary, CUTENSOR_WS_8G).unwrap();
        let _live = alloc.alloc(AllocRole::Auxiliary, TENSOR_8G).unwrap();
        let tail = alloc.alloc(AllocRole::Auxiliary, TENSOR_8G).unwrap();
        assert_eq!(alloc.reserved_bytes(), 24_580 * MIB);
        drop(hole);
        drop(tail);
        let expansions_before = alloc.segment_expansions();
        alloc.take_events();

        let output = if workspace_first {
            let output_alloc = alloc.clone();
            let launch_alloc = alloc.clone();
            run_with_workspace_then_output(
                &mut alloc,
                CUTENSOR_WS_8G,
                || output_alloc.alloc(AllocRole::Output, TENSOR_8G),
                |workspace, output| {
                    launch_alloc.record_launch(workspace, output);
                    Ok(())
                },
                |error| error,
            )
            .unwrap()
        } else {
            let output = alloc.alloc(AllocRole::Output, TENSOR_8G).unwrap();
            let launch_alloc = alloc.clone();
            run_with_workspace(&mut alloc, CUTENSOR_WS_8G, |workspace| {
                launch_alloc.record_launch(workspace, &output);
                Ok(())
            })
            .unwrap();
            output
        };
        let events = alloc.take_events();
        let reserved = alloc.reserved_bytes();
        let added_expansions = alloc.segment_expansions() - expansions_before;
        drop(output);
        (reserved, added_expansions, events)
    };

    // Output-first steals the 8 GiB + 32 KiB bounded hole for the 8 GiB output (expandable_size
    // walk prefers bounded over tail), leaving the 8 GiB tail 32 KiB short for the workspace and
    // forcing a +20 MiB segment expansion.
    let (of_reserved, of_expansions, of_events) = run_single_step_hole(false);
    assert_eq!(of_reserved, 24_600 * MIB);
    assert_eq!(of_expansions, 1);
    assert_eq!(
        &of_events[..2],
        &[
            OrderEvent::Alloc {
                role: AllocRole::Output,
                bytes: TENSOR_8G,
            },
            OrderEvent::Alloc {
                role: AllocRole::Workspace,
                bytes: CUTENSOR_WS_8G,
            },
        ]
    );

    // Workspace-first via `run_with_workspace_then_output` issues the workspace request first:
    // the 8 GiB + 32 KiB workspace takes the bounded hole and the 8 GiB output exact-fits the
    // 8 GiB tail -> zero segment growth and zero new expansions.
    let (wf_reserved, wf_expansions, wf_events) = run_single_step_hole(true);
    assert_eq!(wf_reserved, 24_580 * MIB);
    assert_eq!(wf_expansions, 0);
    assert_eq!(
        wf_events,
        vec![
            OrderEvent::Alloc {
                role: AllocRole::Workspace,
                bytes: CUTENSOR_WS_8G,
            },
            OrderEvent::Alloc {
                role: AllocRole::Output,
                bytes: TENSOR_8G,
            },
            OrderEvent::Launch {
                workspace: Some(CUTENSOR_WS_8G),
                output: TENSOR_8G,
            },
            OrderEvent::Free {
                role: AllocRole::Workspace,
                bytes: CUTENSOR_WS_8G,
            },
        ]
    );

    // Part 2: Whole n30m14 allocation-sequence reproduction against torch's expandable-segment
    // allocator (tensor4all/t4a-gpu-backend#24, #3030).
    //
    // Fixed A100 n30m14 acceptance baselines:
    //   - peak <= 29,184 MiB (28.5 GiB)
    //   - steady <= 0.92 s
    //   - within 1.05x of torch (`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`)
    //   - fidelity match
    //   - FAILING REFERENCE: `CUTENSOR_WORKSPACE_MIN` (27,055 MiB at 1.6 s) — fails the
    //     `steady <= 0.92 s` / within-1.05x-of-torch speed gate and must not be treated as a
    //     passing baseline.
    //
    // Acceptance condition (NOT "step 159 stays flat"): across the whole n30m14 allocation
    // sequence, the reserved bytes at every step and the sequence-wide peak stay comparable to
    // (within 1.05x of) what torch's expandable-segment allocator reserves on the same sequence,
    // and remain within the fixed 29,184 MiB peak ceiling.
    const N30M14_PEAK_CEILING_BYTES: u64 = 29_184 * MIB;
    const TORCH_COMPARABLE_NUM: u128 = 105;
    const TORCH_COMPARABLE_DEN: u128 = 100;
    const TENSOR_4G: u64 = 4 * GIB;
    const TENSOR_1G: u64 = GIB;
    const CUTENSOR_WS_4G: u64 = TENSOR_4G + 32 * KIB;

    #[derive(Clone, Copy)]
    struct N30m14Step {
        label: &'static str,
        output_bytes: u64,
        cutensor_ws_bytes: u64,
        torch_scratch_bytes: u64,
        transpose_after: bool,
    }

    const N30M14_SEQUENCE: &[N30m14Step] = &[
        N30m14Step {
            label: "step 118 (8 GiB contraction)",
            output_bytes: TENSOR_8G,
            cutensor_ws_bytes: CUTENSOR_WS_8G,
            torch_scratch_bytes: TENSOR_8G,
            transpose_after: false,
        },
        N30m14Step {
            label: "step 121 (8 GiB contraction)",
            output_bytes: TENSOR_8G,
            cutensor_ws_bytes: CUTENSOR_WS_8G,
            torch_scratch_bytes: TENSOR_8G,
            transpose_after: false,
        },
        N30m14Step {
            label: "intermediate 8 GiB contraction (small workspace)",
            output_bytes: TENSOR_8G,
            cutensor_ws_bytes: SMALL_WS,
            torch_scratch_bytes: SMALL_WS,
            transpose_after: false,
        },
        N30m14Step {
            label: "step 158 (8 GiB contraction + transpose_to_labels)",
            output_bytes: TENSOR_8G,
            cutensor_ws_bytes: CUTENSOR_WS_8G,
            torch_scratch_bytes: TENSOR_8G,
            transpose_after: true,
        },
        N30m14Step {
            label: "step 159 (8 GiB contraction after transpose)",
            output_bytes: TENSOR_8G,
            cutensor_ws_bytes: CUTENSOR_WS_8G,
            torch_scratch_bytes: TENSOR_8G,
            transpose_after: false,
        },
        N30m14Step {
            label: "post-159 (8 GiB contraction + transpose_to_labels)",
            output_bytes: TENSOR_8G,
            cutensor_ws_bytes: CUTENSOR_WS_8G,
            torch_scratch_bytes: TENSOR_8G,
            transpose_after: true,
        },
        N30m14Step {
            label: "post-159 (8 GiB contraction)",
            output_bytes: TENSOR_8G,
            cutensor_ws_bytes: CUTENSOR_WS_8G,
            torch_scratch_bytes: TENSOR_8G,
            transpose_after: false,
        },
        N30m14Step {
            label: "ramp-down (4 GiB contraction)",
            output_bytes: TENSOR_4G,
            cutensor_ws_bytes: CUTENSOR_WS_4G,
            torch_scratch_bytes: TENSOR_4G,
            transpose_after: false,
        },
        N30m14Step {
            label: "ramp-down (1 GiB contraction)",
            output_bytes: TENSOR_1G,
            cutensor_ws_bytes: SMALL_WS,
            torch_scratch_bytes: SMALL_WS,
            transpose_after: false,
        },
    ];

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum SequenceMode {
        /// Reference expandable-segment allocator run with torch's operand-sized scratch.
        TorchExpandableReference,
        /// Tenferro workspace-first (`run_with_workspace_then_output`) with cuTENSOR workspaces.
        WorkspaceFirst,
        /// Legacy output-first (`alloc_output` then `run_with_workspace`) with cuTENSOR workspaces.
        OutputFirst,
    }

    let run_n30m14_sequence = |mode: SequenceMode| -> Vec<u64> {
        let mut alloc = RecordingSegmentAllocator::new(A100_RESERVE);
        let mut reserved_by_step = Vec::with_capacity(N30M14_SEQUENCE.len() + 1);

        let prelude = alloc.alloc(AllocRole::Auxiliary, 1_290 * MIB).unwrap();
        let mut live = alloc.alloc(AllocRole::Auxiliary, TENSOR_8G).unwrap();
        drop(prelude);
        reserved_by_step.push(alloc.reserved_bytes());

        for step in N30M14_SEQUENCE {
            alloc.take_events();
            let ws_bytes = match mode {
                SequenceMode::TorchExpandableReference => step.torch_scratch_bytes,
                SequenceMode::WorkspaceFirst | SequenceMode::OutputFirst => step.cutensor_ws_bytes,
            };
            let out = match mode {
                SequenceMode::WorkspaceFirst => {
                    let output_alloc = alloc.clone();
                    let launch_alloc = alloc.clone();
                    run_with_workspace_then_output(
                        &mut alloc,
                        ws_bytes,
                        || output_alloc.alloc(AllocRole::Output, step.output_bytes),
                        |workspace, output| {
                            launch_alloc.record_launch(workspace, output);
                            Ok(())
                        },
                        |error| error,
                    )
                    .unwrap()
                }
                SequenceMode::TorchExpandableReference | SequenceMode::OutputFirst => {
                    let output = alloc.alloc(AllocRole::Output, step.output_bytes).unwrap();
                    let launch_alloc = alloc.clone();
                    run_with_workspace(&mut alloc, ws_bytes, |workspace| {
                        launch_alloc.record_launch(workspace, &output);
                        Ok(())
                    })
                    .unwrap();
                    output
                }
            };
            let events = alloc.take_events();
            if mode == SequenceMode::WorkspaceFirst {
                assert_eq!(
                    events[0],
                    OrderEvent::Alloc {
                        role: AllocRole::Workspace,
                        bytes: ws_bytes,
                    },
                    "{}: workspace must be borrowed before output",
                    step.label,
                );
                assert_eq!(
                    events[1],
                    OrderEvent::Alloc {
                        role: AllocRole::Output,
                        bytes: step.output_bytes,
                    },
                    "{}: output must be allocated immediately after workspace",
                    step.label,
                );
            }
            let next_live = if step.transpose_after {
                let tr = alloc
                    .alloc(AllocRole::Auxiliary, step.output_bytes)
                    .unwrap();
                drop(out);
                tr
            } else {
                out
            };
            live = next_live;
            reserved_by_step.push(alloc.reserved_bytes());
        }

        drop(live);
        assert_eq!(alloc.live_allocations(), 0);
        reserved_by_step
    };

    let within_torch_budget = |reserved: u64, torch_ref: u64| -> bool {
        u128::from(reserved) * TORCH_COMPARABLE_DEN <= u128::from(torch_ref) * TORCH_COMPARABLE_NUM
    };

    let torch_reserved = run_n30m14_sequence(SequenceMode::TorchExpandableReference);
    let wf_reserved = run_n30m14_sequence(SequenceMode::WorkspaceFirst);
    let of_reserved = run_n30m14_sequence(SequenceMode::OutputFirst);

    assert_eq!(wf_reserved.len(), torch_reserved.len());
    assert_eq!(of_reserved.len(), torch_reserved.len());

    // Acceptance condition: at every step across the whole n30m14 allocation sequence,
    // workspace-first reserved bytes stay comparable to (within 1.05x of) what torch's
    // expandable-segment allocator reserves.
    for (idx, (&wf, &torch_ref)) in wf_reserved.iter().zip(&torch_reserved).enumerate() {
        let label = if idx == 0 {
            "prologue (prelude + initial 8 GiB live)"
        } else {
            N30M14_SEQUENCE[idx - 1].label
        };
        assert!(
            within_torch_budget(wf, torch_ref),
            "{label}: workspace-first reserved {wf} B exceeds 1.05x of torch expandable-segment \
             reference {torch_ref} B",
        );
    }

    let torch_peak = torch_reserved.iter().copied().max().unwrap();
    let wf_peak = wf_reserved.iter().copied().max().unwrap();
    let of_peak = of_reserved.iter().copied().max().unwrap();

    assert!(
        within_torch_budget(wf_peak, torch_peak),
        "workspace-first peak {wf_peak} B exceeds 1.05x of torch expandable-segment peak \
         {torch_peak} B",
    );
    assert!(
        wf_peak <= N30M14_PEAK_CEILING_BYTES,
        "workspace-first peak {wf_peak} B exceeds fixed 29,184 MiB baseline \
         ({N30M14_PEAK_CEILING_BYTES} B)",
    );

    // Negative control: legacy output-first fails the same whole-sequence condition, inflating
    // reserved bytes past both 1.05x of torch's expandable-segment allocator and the 29,184 MiB
    // ceiling.
    assert!(
        !within_torch_budget(of_peak, torch_peak) && of_peak > N30M14_PEAK_CEILING_BYTES,
        "expected output-first peak ({of_peak} B) to exceed both 1.05x of torch ({torch_peak} B) \
         and the 29,184 MiB ceiling ({N30M14_PEAK_CEILING_BYTES} B)",
    );
}
