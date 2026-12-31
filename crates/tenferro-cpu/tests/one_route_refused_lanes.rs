//! Refused shares cost nothing (E4): `with_lanes` makes no lane and keeps no
//! slot for one before it has accepted the shares. A slot without scratch is
//! invisible to `cache_usage`, so the allocator is the witness.
//!
//! This target owns the process allocator. The counters belong to a thread, so
//! the test harness does not disturb them.

use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
};

use tenferro_core::op::Error;
use tenferro_cpu::one_route::{serial, CpuEngineExt};

struct Counting;

thread_local! {
    static REQUESTED: Cell<usize> = const { Cell::new(0) };
    static LIVE: Cell<isize> = const { Cell::new(0) };
}

fn record(requested: usize, freed: usize) {
    // A thread that ends may free after its counters are gone.
    let _ = REQUESTED.try_with(|bytes| bytes.set(bytes.get() + requested));
    let _ = LIVE.try_with(|bytes| bytes.set(bytes.get() + requested as isize - freed as isize));
}

// SAFETY: every method forwards to the system allocator with the caller's
// pointer and layout; the counters only observe.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record(layout.size(), 0);
        // SAFETY: the caller's layout, unchanged.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        record(0, layout.size());
        // SAFETY: the caller's pointer and layout, unchanged.
        unsafe { System.dealloc(pointer, layout) }
    }

    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        record(size, layout.size());
        // SAFETY: all three arguments are the caller's, unchanged.
        unsafe { System.realloc(pointer, layout, size) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

#[test]
fn refused_shares_make_no_lane_and_leave_nothing_behind() {
    const LANES: usize = 100_000;
    let mut last_is_zero = vec![1; LANES];
    last_is_zero[LANES - 1] = 0;
    let requests = [
        vec![2],
        vec![1, 1],
        vec![1, 0],
        vec![usize::MAX, 2],
        vec![1; LANES],
        vec![0; LANES],
        last_is_zero,
    ];
    let mut engine = serial();
    for shares in &requests {
        let (requested, live) = (REQUESTED.get(), LIVE.get());
        let refused = engine.with_lanes(shares, |_, _| -> () { unreachable!() });
        assert!(matches!(refused, Err(Error::Lanes(_))));
        drop(refused);
        let lanes = shares.len();
        // Only the message, whose length does not depend on the shares.
        let requested = REQUESTED.get() - requested;
        assert!(requested < 1024, "{requested} bytes for {lanes} lanes");
        assert_eq!(LIVE.get(), live, "retained for {lanes} lanes");
    }
    // The first accepted split makes its slot, so the counters do see one.
    let live = LIVE.get();
    assert_eq!(engine.with_lanes(&[1], |i, _| i).unwrap(), [0]);
    assert!(LIVE.get() > live);
}
