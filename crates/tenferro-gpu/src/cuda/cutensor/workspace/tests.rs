//! The workspace limit and the per-call workspace, without a device (#2998).

use std::cell::RefCell;
use std::rc::Rc;

use super::{
    available_bytes, available_bytes_after_reserve, call_bytes, plan_limit, run_with_workspace,
    run_with_workspace_before_output, trace_line, Fallback, FallbackLog, Limit, WorkspacePool,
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

#[test]
fn an_allocating_call_borrows_workspace_before_output_and_releases_workspace_after_launch() {
    let mut pool = FakePool::new();
    let events = Rc::clone(&pool.events);
    let output = run_with_workspace_before_output(
        &mut pool,
        8192,
        |pool| pool.take(4096),
        |workspace, output| {
            let ws = workspace.expect("nonzero workspace must be borrowed");
            assert_eq!(ws.id, 0, "workspace is borrowed first");
            assert_eq!(output.id, 1, "output is allocated second");
            assert_eq!(output.bytes, 4096);
            events.borrow_mut().push(Event::Launch {
                id: Some(ws.id),
                bytes: ws.bytes,
            });
            Ok(())
        },
    )
    .expect("allocating call succeeds");
    assert_eq!(
        pool.events(),
        vec![
            Event::Take { id: 0, bytes: 8192 },
            Event::Take { id: 1, bytes: 4096 },
            Event::Launch {
                id: Some(0),
                bytes: 8192,
            },
            Event::Release { id: 0 },
        ]
    );
    assert_eq!(
        pool.blocks_in_use(),
        1,
        "only the surviving output stays live after workspace release"
    );
    drop(output);
    assert_eq!(pool.events().last(), Some(&Event::Release { id: 1 }));
    assert_eq!(pool.blocks_in_use(), 0);
}

#[test]
fn a_failed_output_allocation_still_releases_the_borrowed_workspace() {
    let mut pool = FakePool::new();
    let result: Result<FakeBuffer, String> = run_with_workspace_before_output(
        &mut pool,
        8192,
        |_pool| Err("output allocation refused".to_owned()),
        |_workspace, _output| unreachable!("launch must not run when output allocation fails"),
    );
    assert_eq!(result.err(), Some("output allocation refused".to_owned()));
    assert_eq!(
        pool.events(),
        vec![Event::Take { id: 0, bytes: 8192 }, Event::Release { id: 0 }]
    );
    assert_eq!(pool.blocks_in_use(), 0);
}

#[test]
fn a_failed_allocating_launch_releases_both_workspace_and_output() {
    let mut pool = FakePool::new();
    let events = Rc::clone(&pool.events);
    let result = run_with_workspace_before_output(
        &mut pool,
        8192,
        |pool| pool.take(4096),
        |workspace, _output| {
            let (id, bytes) = workspace.map_or((None, 0), |buffer| (Some(buffer.id), buffer.bytes));
            events.borrow_mut().push(Event::Launch { id, bytes });
            Err("allocating launch refused".to_owned())
        },
    );
    assert_eq!(result.err(), Some("allocating launch refused".to_owned()));
    assert_eq!(
        pool.events(),
        vec![
            Event::Take { id: 0, bytes: 8192 },
            Event::Take { id: 1, bytes: 4096 },
            Event::Launch {
                id: Some(0),
                bytes: 8192,
            },
            Event::Release { id: 0 },
            Event::Release { id: 1 },
        ]
    );
    assert_eq!(pool.blocks_in_use(), 0);
}

#[test]
fn a_zero_workspace_allocating_call_allocates_only_output_and_launches_with_null_workspace() {
    let mut pool = FakePool::new();
    let events = Rc::clone(&pool.events);
    let output = run_with_workspace_before_output(
        &mut pool,
        0,
        |pool| pool.take(4096),
        |workspace, output| {
            assert!(workspace.is_none(), "zero workspace must not borrow");
            assert_eq!(output.id, 0);
            events
                .borrow_mut()
                .push(Event::Launch { id: None, bytes: 0 });
            Ok(())
        },
    )
    .expect("zero-workspace allocating call succeeds");
    assert_eq!(
        pool.events(),
        vec![
            Event::Take { id: 0, bytes: 4096 },
            Event::Launch { id: None, bytes: 0 },
        ]
    );
    assert_eq!(pool.reserved_blocks(), 1);
    assert_eq!(pool.blocks_in_use(), 1);
    drop(output);
    assert_eq!(pool.blocks_in_use(), 0);
}

#[test]
fn an_undersized_workspace_is_rejected_before_allocating_output() {
    let mut pool = FakePool::new();
    pool.shortfall = 1;
    let result: Result<FakeBuffer, String> = run_with_workspace_before_output(
        &mut pool,
        8192,
        |_pool| unreachable!("output must not be allocated after an undersized workspace"),
        |_workspace, _output| unreachable!("launch must not run after an undersized workspace"),
    );
    assert_eq!(result.err(), Some("needed 8192, got 8191".to_owned()));
    assert_eq!(
        pool.events(),
        vec![Event::Take { id: 0, bytes: 8192 }, Event::Release { id: 0 }]
    );
    assert_eq!(pool.blocks_in_use(), 0);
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
