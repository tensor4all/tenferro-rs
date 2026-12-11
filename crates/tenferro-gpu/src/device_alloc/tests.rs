//! The allocator core against a fake backend: what it asks of the device, not how fast.

use super::*;

const GRAN: u64 = 1 << 20;

/// Every backend call the fake saw, in order.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Call {
    ReserveVa(u64),
    FreeVa(u64, u64),
    Create(u64),
    Release(u64),
    Map(u64, u64, u64),
    Unmap(u64, u64),
    SetAccess(u64, u64),
    Alloc(u64),
    Free(u64),
    Record(StreamKey),
    Wait(u64),
    Sync(StreamKey),
}

/// A device with `capacity` bytes of physical memory and an address space handed out upwards.
struct Fake {
    vmm: bool,
    capacity: u64,
    total: u64,
    /// Physical bytes currently created (VMM) or allocated (fallback).
    live: u64,
    next_va: u64,
    next_chunk: u64,
    next_event: u64,
    /// Events a test declared complete.
    done: BTreeSet<u64>,
    /// Fallback allocations and their sizes.
    allocations: BTreeMap<u64, u64>,
    /// One-shot injected failure: let this many `create_phys` calls through, then report
    /// out of memory once. It makes the allocator's out-of-memory path run while the device
    /// still has room, which is the only way to see what the recovery and its retry do.
    fail_create_after: Option<usize>,
    /// One-shot injected failure: let this many `map` calls through, then fail once. It makes
    /// `map_range` roll back the pages it had mapped, so their chunks reach the idle list
    /// while capacity is free.
    fail_map_after: Option<usize>,
    calls: Vec<Call>,
}

impl Fake {
    fn vmm(capacity: u64, total: u64) -> Self {
        Self {
            vmm: true,
            capacity,
            total,
            live: 0,
            next_va: 1 << 40,
            next_chunk: 1,
            next_event: 1,
            done: BTreeSet::new(),
            allocations: BTreeMap::new(),
            fail_create_after: None,
            fail_map_after: None,
            calls: Vec::new(),
        }
    }

    fn without_vmm(capacity: u64) -> Self {
        Self {
            vmm: false,
            ..Self::vmm(capacity, capacity)
        }
    }

    fn count(&self, matches: impl Fn(&Call) -> bool) -> usize {
        self.calls.iter().filter(|call| matches(call)).count()
    }

    fn creates(&self) -> usize {
        self.count(|c| matches!(c, Call::Create(_)))
    }

    fn releases(&self) -> usize {
        self.count(|c| matches!(c, Call::Release(_)))
    }

    fn unmaps(&self) -> usize {
        self.count(|c| matches!(c, Call::Unmap(..)))
    }

    fn set_access(&self) -> Vec<(u64, u64)> {
        self.calls
            .iter()
            .filter_map(|c| match c {
                Call::SetAccess(va, bytes) => Some((*va, *bytes)),
                _ => None,
            })
            .collect()
    }

    fn maps(&self) -> Vec<(u64, u64, u64)> {
        self.calls
            .iter()
            .filter_map(|c| match c {
                Call::Map(va, bytes, phys) => Some((*va, *bytes, *phys)),
                _ => None,
            })
            .collect()
    }

    /// Fail the `map` call after the next `after` ones succeeded.
    fn fail_map_after(&mut self, after: usize) {
        self.fail_map_after = Some(after);
    }

    /// Fail `create_phys` after the next `after` calls succeeded.
    fn fail_create_after(&mut self, after: usize) {
        self.fail_create_after = Some(after);
    }
}

impl VmmBackend for Fake {
    type Phys = u64;
    type Event = u64;

    fn vmm_supported(&self) -> bool {
        self.vmm
    }

    fn granularity(&mut self) -> Result<u64, BackendError> {
        Ok(GRAN)
    }

    fn device_total_bytes(&self) -> u64 {
        self.total
    }

    fn reserve_va(&mut self, bytes: u64) -> Result<u64, BackendError> {
        self.calls.push(Call::ReserveVa(bytes));
        let va = self.next_va;
        // Leave a gap so two ranges are never adjacent by accident.
        self.next_va += bytes + GRAN;
        Ok(va)
    }

    fn free_va(&mut self, va: u64, bytes: u64) {
        self.calls.push(Call::FreeVa(va, bytes));
    }

    fn create_phys(&mut self, bytes: u64) -> Result<u64, BackendError> {
        match self.fail_create_after {
            Some(0) => {
                self.fail_create_after = None;
                return Err(BackendError::OutOfMemory {
                    call: "create_phys",
                });
            }
            Some(left) => self.fail_create_after = Some(left - 1),
            None => {}
        }
        if self.live + bytes > self.capacity {
            return Err(BackendError::OutOfMemory {
                call: "create_phys",
            });
        }
        self.live += bytes;
        let chunk = self.next_chunk;
        self.next_chunk += 1;
        self.calls.push(Call::Create(chunk));
        Ok(chunk)
    }

    fn release_phys(&mut self, phys: u64) {
        self.live -= GRAN;
        self.calls.push(Call::Release(phys));
    }

    fn map(&mut self, va: u64, bytes: u64, phys: &u64) -> Result<(), BackendError> {
        self.calls.push(Call::Map(va, bytes, *phys));
        match self.fail_map_after {
            Some(0) => {
                self.fail_map_after = None;
                return Err(BackendError::Driver {
                    call: "map",
                    detail: "the test asked for a failure".to_string(),
                });
            }
            Some(left) => self.fail_map_after = Some(left - 1),
            None => {}
        }
        Ok(())
    }

    fn unmap(&mut self, va: u64, bytes: u64) -> Result<(), BackendError> {
        self.calls.push(Call::Unmap(va, bytes));
        Ok(())
    }

    fn set_access(&mut self, va: u64, bytes: u64) -> Result<(), BackendError> {
        self.calls.push(Call::SetAccess(va, bytes));
        Ok(())
    }

    fn alloc(&mut self, bytes: u64) -> Result<u64, BackendError> {
        if self.live + bytes > self.capacity {
            return Err(BackendError::OutOfMemory { call: "alloc" });
        }
        self.live += bytes;
        let ptr = self.next_va;
        self.next_va += bytes + GRAN;
        self.allocations.insert(ptr, bytes);
        self.calls.push(Call::Alloc(bytes));
        Ok(ptr)
    }

    fn free(&mut self, ptr: u64) {
        if let Some(bytes) = self.allocations.remove(&ptr) {
            self.live -= bytes;
        }
        self.calls.push(Call::Free(ptr));
    }

    fn record_event(&mut self, stream: StreamKey) -> Result<u64, BackendError> {
        self.calls.push(Call::Record(stream));
        let event = self.next_event;
        self.next_event += 1;
        Ok(event)
    }

    fn event_done(&mut self, event: &u64) -> Result<bool, BackendError> {
        Ok(self.done.contains(event))
    }

    fn event_wait(&mut self, event: &u64) -> Result<(), BackendError> {
        self.calls.push(Call::Wait(*event));
        self.done.insert(*event);
        Ok(())
    }

    fn destroy_event(&mut self, _event: u64) {}

    fn synchronize(&mut self, stream: StreamKey) -> Result<(), BackendError> {
        self.calls.push(Call::Sync(stream));
        Ok(())
    }
}

const S: StreamKey = 7;
const OTHER: StreamKey = 9;

fn allocator(capacity_pages: u64, total_pages: u64) -> Allocator<Fake> {
    Allocator::new(Fake::vmm(capacity_pages * GRAN, total_pages * GRAN))
        .expect("the fake reports its granularity")
}

/// The index of the first call matching `what`.
fn first(calls: &[Call], what: &str, matches: impl Fn(&Call) -> bool) -> usize {
    calls
        .iter()
        .position(matches)
        .unwrap_or_else(|| panic!("no {what} call in {calls:?}"))
}

/// The index of the last call matching `what`.
fn last(calls: &[Call], what: &str, matches: impl Fn(&Call) -> bool) -> usize {
    calls
        .iter()
        .rposition(matches)
        .unwrap_or_else(|| panic!("no {what} call in {calls:?}"))
}

/// Assert that the call at `earlier` precedes the one at `later`, naming both.
fn before(calls: &[Call], earlier: (&str, usize), later: (&str, usize)) {
    assert!(
        earlier.1 < later.1,
        "{} at {} must precede {} at {} in {calls:?}",
        earlier.0,
        earlier.1,
        later.0,
        later.1
    );
}

#[test]
fn the_first_request_reserves_one_device_sized_range_and_splits_it() {
    let mut alloc = allocator(16, 16);
    let a = alloc.allocate(S, 1000).expect("a fits");
    let b = alloc.allocate(S, 1000).expect("b fits");
    assert_eq!(
        alloc.backend().count(|c| matches!(c, Call::ReserveVa(_))),
        1
    );
    assert_eq!(alloc.backend().calls[0], Call::ReserveVa(16 * GRAN));
    // Sizes are aligned up and the second block starts where the first one ends.
    assert_eq!(b, a + 1024);
    let stats = alloc.stats();
    assert_eq!(stats.used_bytes, 2048);
    assert_eq!(stats.largest_free_bytes, 16 * GRAN - 2048);
    // Both share the first page, which was mapped once.
    assert_eq!(stats.mapped_bytes, GRAN);
    assert_eq!(alloc.backend().creates(), 1);
}

#[test]
fn freed_neighbours_coalesce_into_one_free_range() {
    let mut alloc = allocator(16, 16);
    let a = alloc.allocate(S, GRAN).expect("a fits");
    let b = alloc.allocate(S, GRAN).expect("b fits");
    let c = alloc.allocate(S, GRAN).expect("c fits");
    alloc.free(a).expect("a is live");
    alloc.free(c).expect("c is live");
    // b still separates a from the rest of the range.
    assert_eq!(alloc.stats().largest_free_bytes, 16 * GRAN - 2 * GRAN);
    alloc.free(b).expect("b is live");
    assert_eq!(alloc.stats().largest_free_bytes, 16 * GRAN);
    assert_eq!(alloc.stats().used_bytes, 0);
    // The whole range is one block again, so a request of all of it lands at its base.
    assert_eq!(
        alloc
            .allocate(S, 16 * GRAN)
            .expect("the whole range is free"),
        a
    );
}

#[test]
fn best_fit_takes_the_smallest_free_range_that_holds_the_request() {
    let mut alloc = allocator(16, 16);
    let big = alloc.allocate(S, 3 * GRAN).expect("fits");
    let _sep1 = alloc.allocate(S, GRAN).expect("fits");
    let small = alloc.allocate(S, GRAN).expect("fits");
    let _sep2 = alloc.allocate(S, GRAN).expect("fits");
    alloc.free(big).expect("live");
    alloc.free(small).expect("live");
    // Free ranges now: 3 pages at `big`, 1 page at `small`, and the tail.
    assert_eq!(alloc.allocate(S, GRAN).expect("fits"), small);
    assert_eq!(alloc.allocate(S, 2 * GRAN).expect("fits"), big);
}

#[test]
fn a_freed_and_rerequested_chunk_is_not_created_again() {
    let mut alloc = allocator(16, 16);
    let a = alloc.allocate(S, 4 * GRAN).expect("fits");
    assert_eq!(alloc.backend().creates(), 4);
    alloc.free(a).expect("live");
    let again = alloc.allocate(S, 4 * GRAN).expect("fits");
    assert_eq!(again, a);
    assert_eq!(alloc.backend().creates(), 4, "the pages stayed mapped");
    // An ordinary free never unmaps or releases.
    assert_eq!(alloc.backend().unmaps(), 0);
    assert_eq!(alloc.backend().releases(), 0);
}

#[test]
fn set_access_is_called_once_per_contiguous_run_of_new_pages() {
    let mut alloc = allocator(16, 16);
    let a = alloc.allocate(S, 4 * GRAN).expect("fits");
    assert_eq!(alloc.backend().set_access(), vec![(a, 4 * GRAN)]);
    assert_eq!(alloc.backend().count(|c| matches!(c, Call::Map(..))), 4);
    // A request across one mapped page and two new ones makes one call for the new two.
    alloc.free(a).expect("live");
    let b = alloc.allocate(S, 6 * GRAN).expect("fits");
    assert_eq!(b, a);
    assert_eq!(
        alloc.backend().set_access(),
        vec![(a, 4 * GRAN), (a + 4 * GRAN, 2 * GRAN)]
    );
}

#[test]
fn set_access_is_two_calls_when_one_request_maps_two_runs_around_a_mapped_page() {
    // Sixteen pages of memory. Pages 0 and 1 (a's) end up unmapped, pages 2 and 3 (b's) stay
    // mapped, and pages 4 and 5 (c's) end up unmapped, all inside the one free range the last
    // request is served from. `e` keeps c's range apart from the tail, so that freeing c leaves
    // it as a range of its own instead of coalescing it with the empty tail.
    let mut alloc = allocator(16, 16);
    let a = alloc.allocate(S, 2 * GRAN).expect("fits");
    let b = alloc.allocate(S, 2 * GRAN).expect("fits");
    let c = alloc.allocate(S, 2 * GRAN).expect("fits");
    let e = alloc.allocate(S, 2 * GRAN).expect("fits");
    alloc.free(a).expect("live");
    alloc.free(c).expect("live");
    // The out-of-memory path unmaps the free pages of `a` and `c` and keeps `b`'s mapped; the
    // failure is injected so that the device keeps room for the retry and for the request
    // below. `b` is then freed, so the three ranges coalesce into one hole-punched free range.
    alloc.backend_mut().fail_create_after(1);
    let d = alloc.allocate(S, 4 * GRAN).expect("the retry fits");
    assert_eq!(d, e + 2 * GRAN);
    assert_eq!(alloc.stats().oom_recoveries, 1);
    assert_eq!(
        alloc.backend().unmaps(),
        5,
        "the failed attempt's one page, a's two and c's two"
    );
    alloc.free(b).expect("live");

    // Pages 2 and 3 of `a`'s range are still mapped and must not be mapped or touched again.
    let set_access_before = alloc.backend().set_access().len();
    let maps_before = alloc.backend().maps().len();
    let creates_before = alloc.backend().creates();
    assert_eq!(alloc.allocate(S, 6 * GRAN).expect("fits"), a);
    let calls = &alloc.backend().calls;
    assert_eq!(
        alloc.backend().set_access()[set_access_before..],
        [(a, 2 * GRAN), (a + 4 * GRAN, 2 * GRAN)],
        "one set_access per run of new pages, and none across the mapped pages 2 and 3: {calls:?}"
    );
    assert_eq!(
        alloc.backend().maps()[maps_before..]
            .iter()
            .map(|&(va, _, _)| va)
            .collect::<Vec<_>>(),
        vec![a, a + GRAN, a + 4 * GRAN, a + 5 * GRAN],
        "only the unmapped pages are mapped: {calls:?}"
    );
    assert_eq!(
        alloc.backend().creates(),
        creates_before + 3,
        "one page came from the idle list: {calls:?}"
    );
    assert_eq!(alloc.stats().mapped_bytes, 12 * GRAN);
}

#[test]
fn out_of_memory_unmaps_free_pages_and_maps_them_where_the_request_fits() {
    // Six pages of memory in a sixteen-page address space.
    let mut alloc = allocator(6, 16);
    let a = alloc.allocate(S, 2 * GRAN).expect("fits");
    let keep = alloc.allocate(S, 2 * GRAN).expect("fits");
    alloc.free(a).expect("live");
    // Mapped: 4 pages (a's 2 now free, keep's 2). Free physical: 2 pages. The request needs 4
    // contiguous pages; best fit puts it after `keep`, where nothing is mapped yet.
    let creates_before = alloc.backend().creates();
    let big = alloc.allocate(S, 4 * GRAN).expect("the retry fits");
    assert_eq!(big, keep + 2 * GRAN);
    let stats = alloc.stats();
    assert_eq!(stats.oom_recoveries, 1);
    // The recovery synchronized the stream and unmapped a's two pages; the retry mapped their
    // chunks (and the two the failed first attempt had mapped and given back) after `keep`.
    let calls = &alloc.backend().calls;
    assert!(calls.contains(&Call::Sync(S)));
    assert!(calls.contains(&Call::Unmap(a, GRAN)));
    assert!(calls.contains(&Call::Unmap(a + GRAN, GRAN)));
    assert_eq!(alloc.backend().unmaps(), 4);
    assert_eq!(alloc.backend().creates() - creates_before, 2);
    assert_eq!(alloc.backend().releases(), 0, "the retry succeeded");
    assert_eq!(stats.mapped_bytes, 6 * GRAN);
    assert_eq!(stats.idle_chunk_bytes, 0);
    // The order is the safety argument: a page is unmapped only after the stream that ran work
    // on it was synchronized, and the retry maps the freed pages only after they are unmapped.
    // The two unmaps before the synchronize are the failed attempt's own rollback.
    let sync = first(calls, "synchronize", |c| matches!(c, Call::Sync(_)));
    let rollback = last(
        calls,
        "rollback unmap",
        |c| matches!(c, Call::Unmap(va, _) if *va == big || *va == big + GRAN),
    );
    before(calls, ("rollback unmap", rollback), ("synchronize", sync));
    let recovery_unmap = first(
        calls,
        "recovery unmap",
        |c| matches!(c, Call::Unmap(va, _) if *va == a || *va == a + GRAN),
    );
    for page in [a, a + GRAN] {
        before(
            calls,
            ("synchronize", sync),
            (
                "recovery unmap",
                first(
                    calls,
                    "recovery unmap",
                    |c| matches!(c, Call::Unmap(va, _) if *va == page),
                ),
            ),
        );
    }
    before(
        calls,
        ("recovery unmap", recovery_unmap),
        (
            "retry map",
            last(calls, "retry map", |c| matches!(c, Call::Map(..))),
        ),
    );
}

#[test]
fn out_of_memory_after_the_retry_releases_idle_chunks_and_reports() {
    let mut alloc = allocator(4, 16);
    let a = alloc.allocate(S, 2 * GRAN).expect("fits");
    let _keep = alloc.allocate(S, 2 * GRAN).expect("fits");
    alloc.free(a).expect("live");
    let error = alloc
        .allocate(S, 3 * GRAN)
        .expect_err("needs more than the device has");
    let AllocError::OutOfMemory { requested, stats } = error else {
        panic!("expected out of memory, got {error:?}");
    };
    assert_eq!(requested, 3 * GRAN);
    // Exactly one recovery, and the idle chunks went back to the driver afterwards.
    assert_eq!(stats.oom_recoveries, 1);
    assert_eq!(stats.idle_chunk_bytes, 0);
    assert_eq!(alloc.backend().releases(), 2);
    assert_eq!(alloc.backend().live, 2 * GRAN);
    // The order is the safety argument here too: the recovery unmaps the free pages only after
    // the stream drain, the retry consumes and gives those chunks back, and `release_idle` runs
    // only after that retry failed, as the last backend call before the error is reported.
    let calls = &alloc.backend().calls;
    let sync = first(calls, "synchronize", |c| matches!(c, Call::Sync(_)));
    let recovery_unmap = first(
        calls,
        "recovery unmap",
        |c| matches!(c, Call::Unmap(va, _) if *va == a || *va == a + GRAN),
    );
    let retry_map = last(calls, "retry map", |c| matches!(c, Call::Map(..)));
    let release = first(calls, "release idle chunk", |c| {
        matches!(c, Call::Release(_))
    });
    before(
        calls,
        ("synchronize", sync),
        ("recovery unmap", recovery_unmap),
    );
    before(
        calls,
        ("recovery unmap", recovery_unmap),
        ("retry map", retry_map),
    );
    before(
        calls,
        ("retry map", retry_map),
        ("release idle chunk", release),
    );
    assert_eq!(
        last(calls, "release idle chunk", |c| matches!(
            c,
            Call::Release(_)
        )),
        calls.len() - 1,
        "the release is the last backend call, so the report follows it: {calls:?}"
    );
    // The allocator still serves what fits.
    alloc.allocate(S, 2 * GRAN).expect("two pages fit");
}

#[test]
fn a_block_used_on_another_stream_waits_for_its_event() {
    let mut alloc = allocator(16, 16);
    let a = alloc.allocate(S, GRAN).expect("fits");
    alloc.record_stream(a, OTHER).expect("live");
    alloc
        .record_stream(a, S)
        .expect("the owner is not recorded");
    alloc.free(a).expect("live");
    assert_eq!(alloc.backend().count(|c| *c == Call::Record(OTHER)), 1);
    assert_eq!(alloc.backend().count(|c| *c == Call::Record(S)), 0);
    // The event has not completed: the block is not reused.
    let b = alloc.allocate(S, GRAN).expect("fits");
    assert_ne!(b, a);
    assert_eq!(alloc.stats().used_bytes, 2 * GRAN);
    // Once it completed, the next request gets the block back.
    alloc.backend_mut().done.insert(1);
    let c = alloc.allocate(S, GRAN).expect("fits");
    assert_eq!(c, a);
}

/// Only a block used on another stream needs the driver to be freed; a same-stream free makes no
/// backend call, which is what lets a tensor drop free its block without the device context.
#[test]
fn only_a_block_used_on_another_stream_needs_the_driver_to_be_freed() {
    let mut alloc = allocator(16, 16);
    let local = alloc.allocate(S, GRAN).expect("fits");
    let shared = alloc.allocate(S, GRAN).expect("fits");
    alloc.record_stream(shared, OTHER).expect("live");
    assert!(!alloc.free_needs_driver(local));
    assert!(alloc.free_needs_driver(shared));
    // An unknown address is not a driver free (the free itself reports it).
    assert!(!alloc.free_needs_driver(local + 1));
    let calls = alloc.backend().calls.len();
    alloc.free(local).expect("live");
    assert_eq!(
        alloc.backend().calls.len(),
        calls,
        "a local free calls nothing"
    );
    // A freed block is no longer live, so it needs nothing either.
    assert!(!alloc.free_needs_driver(local));
    alloc.free(shared).expect("live");
    assert!(
        alloc.backend().calls.len() > calls,
        "a shared free records an event"
    );
    assert!(!alloc.free_needs_driver(shared));
}

#[test]
fn the_out_of_memory_path_waits_for_pending_events() {
    let mut alloc = allocator(2, 16);
    let a = alloc.allocate(S, 2 * GRAN).expect("fits");
    alloc.record_stream(a, OTHER).expect("live");
    alloc.free(a).expect("live");
    // All memory is in the pending block; only waiting for its event frees it.
    let b = alloc
        .allocate(S, 2 * GRAN)
        .expect("the recovery waits and reuses");
    assert_eq!(b, a);
    assert_eq!(alloc.backend().count(|c| matches!(c, Call::Wait(1))), 1);
    assert_eq!(alloc.backend().creates(), 2);
    // Waiting for the pending event comes first, the stream drain second, and the unmap of the
    // freed pages after both.
    let calls = &alloc.backend().calls;
    let wait = first(calls, "event wait", |c| matches!(c, Call::Wait(_)));
    let sync = first(calls, "synchronize", |c| matches!(c, Call::Sync(_)));
    let recovery_unmap = first(calls, "recovery unmap", |c| matches!(c, Call::Unmap(..)));
    let retry_map = last(calls, "retry map", |c| matches!(c, Call::Map(..)));
    before(calls, ("event wait", wait), ("synchronize", sync));
    before(
        calls,
        ("synchronize", sync),
        ("recovery unmap", recovery_unmap),
    );
    before(
        calls,
        ("recovery unmap", recovery_unmap),
        ("retry map", retry_map),
    );
}

#[test]
fn a_mapping_takes_a_chunk_from_the_idle_list_before_creating_one() {
    // The device has room for many more chunks, so a `create_phys`-before-idle
    // implementation would succeed here and be visible: the rollback of a failed `map` is what
    // puts chunks on the idle list.
    let mut alloc = allocator(16, 16);
    alloc.backend_mut().fail_map_after(2);
    let error = alloc
        .allocate(S, 4 * GRAN)
        .expect_err("the fake failed the third map");
    assert!(
        matches!(
            error,
            AllocError::Backend(BackendError::Driver { call: "map", .. })
        ),
        "expected the injected map failure, got {error:?}"
    );
    // Pages 0 and 1 were rolled back and the third page's chunk never got mapped: three chunks
    // are idle, nothing is mapped, and no physical memory was released.
    assert_eq!(alloc.backend().creates(), 3);
    assert_eq!(alloc.backend().unmaps(), 2);
    assert_eq!(alloc.backend().releases(), 0);
    let stats = alloc.stats();
    assert_eq!(stats.mapped_bytes, 0);
    assert_eq!(stats.idle_chunk_bytes, 3 * GRAN);
    // The next page takes the most recently idled chunk (3, 1, 2 pushed in that order) and
    // creates nothing.
    let a = alloc.allocate(S, GRAN).expect("fits");
    let calls = &alloc.backend().calls;
    assert_eq!(alloc.backend().creates(), 3, "no new chunk: {calls:?}");
    assert_eq!(
        alloc.backend().maps().last(),
        Some(&(a, GRAN, 2)),
        "the page was mapped from the idle list: {calls:?}"
    );
    assert_eq!(alloc.stats().idle_chunk_bytes, 2 * GRAN);
    assert_eq!(alloc.stats().mapped_bytes, GRAN);
}

#[test]
fn streams_do_not_share_free_ranges() {
    let mut alloc = allocator(16, 16);
    let a = alloc.allocate(S, GRAN).expect("fits");
    alloc.free(a).expect("live");
    let b = alloc.allocate(OTHER, GRAN).expect("fits");
    assert_ne!(b, a);
    assert_eq!(
        alloc.backend().count(|c| matches!(c, Call::ReserveVa(_))),
        2
    );
}

#[test]
fn a_request_larger_than_the_range_reserves_a_range_of_its_own() {
    let mut alloc = allocator(16, 4);
    let a = alloc.allocate(S, GRAN).expect("fits");
    let big = alloc.allocate(S, 6 * GRAN).expect("fits");
    assert_ne!(big, a);
    assert!(alloc.backend().calls.contains(&Call::ReserveVa(6 * GRAN)));
    assert_eq!(alloc.stats().reserved_bytes, 10 * GRAN);
}

#[test]
fn unknown_and_double_frees_are_refused() {
    let mut alloc = allocator(16, 16);
    let a = alloc.allocate(S, GRAN).expect("fits");
    assert_eq!(
        alloc.free(a + 256),
        Err(AllocError::UnknownPointer { address: a + 256 })
    );
    alloc.free(a).expect("live");
    assert_eq!(
        alloc.free(a),
        Err(AllocError::UnknownPointer { address: a })
    );
    assert!(alloc.record_stream(a, OTHER).is_err());
}

#[test]
fn teardown_gives_every_chunk_and_range_back() {
    let mut alloc = allocator(16, 16);
    let a = alloc.allocate(S, 3 * GRAN).expect("fits");
    let _b = alloc.allocate(S, GRAN).expect("fits");
    alloc.free(a).expect("live");
    alloc.teardown().expect("the fake never fails");
    assert_eq!(alloc.backend().live, 0);
    assert_eq!(alloc.backend().releases(), 4);
    assert_eq!(alloc.backend().count(|c| matches!(c, Call::FreeVa(..))), 1);
    assert_eq!(alloc.stats().mapped_bytes, 0);
    assert_eq!(alloc.stats().reserved_bytes, 0);
    // And it serves again.
    alloc.allocate(S, GRAN).expect("fits after teardown");
}

#[test]
fn without_vmm_plain_allocations_split_coalesce_and_are_freed_on_out_of_memory() {
    let mut alloc = Allocator::new(Fake::without_vmm(4 * GRAN)).expect("no granularity asked");
    assert!(!alloc.uses_vmm());
    let a = alloc.allocate(S, 3 * GRAN).expect("fits");
    alloc.free(a).expect("live");
    // A smaller request is split out of the cached allocation.
    let b = alloc.allocate(S, GRAN).expect("fits");
    assert_eq!(b, a);
    alloc.free(b).expect("live");
    assert_eq!(alloc.backend().count(|c| matches!(c, Call::Alloc(_))), 1);
    // 4 pages needed, 3 cached and 1 free on the device: the recovery frees the cached one.
    let c = alloc.allocate(S, 4 * GRAN).expect("the retry fits");
    assert_ne!(c, a);
    assert_eq!(alloc.backend().count(|c| matches!(c, Call::Free(_))), 1);
    assert_eq!(alloc.stats().oom_recoveries, 1);
    assert_eq!(alloc.stats().reserved_bytes, 4 * GRAN);
    // The cache is given back after the stream drain and before the retry's allocation.
    let calls = &alloc.backend().calls;
    let sync = first(calls, "synchronize", |c| matches!(c, Call::Sync(_)));
    let freed = first(calls, "free", |c| matches!(c, Call::Free(_)));
    let retry = last(calls, "retry alloc", |c| matches!(c, Call::Alloc(_)));
    before(calls, ("synchronize", sync), ("free", freed));
    before(calls, ("free", freed), ("retry alloc", retry));
}

#[test]
fn stats_display_names_every_counter() {
    let line = Stats::default().to_string();
    for name in [
        "reserved_bytes",
        "mapped_bytes",
        "used_bytes",
        "largest_free_bytes",
        "idle_chunk_bytes",
        "set_access_calls",
        "oom_recoveries",
    ] {
        assert!(line.contains(name), "{name} missing from {line}");
    }
}
