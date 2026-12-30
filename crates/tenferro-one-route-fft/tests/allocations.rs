//! A warm transform allocates nothing: its output comes from the pool, and the
//! entry keeps its records inline.

use num_complex::Complex64;
use std::{
    alloc::{GlobalAlloc, Layout as AllocLayout, System},
    cell::Cell,
};
use tenferro_core::{
    layout::Layout,
    op::{apply, run_into},
    tensor::Tensor,
};
use tenferro_cpu::one_route::serial;
use tenferro_one_route_fft::{C2c, Direction, Normalisation};

const N: usize = 1024;

thread_local! { static ALLOCATIONS: Cell<usize> = const { Cell::new(0) }; }

struct Counting;

fn count() {
    ALLOCATIONS.with(|n| n.set(n.get() + 1));
}

// SAFETY: every request is forwarded unchanged to the system allocator.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: AllocLayout) -> *mut u8 {
        count();
        unsafe { System.alloc(layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: AllocLayout) -> *mut u8 {
        count();
        unsafe { System.alloc_zeroed(layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: AllocLayout, new_size: usize) -> *mut u8 {
        count();
        unsafe { System.realloc(ptr, layout, new_size) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: AllocLayout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

fn allocations(f: impl FnOnce()) -> usize {
    let before = ALLOCATIONS.with(Cell::get);
    f();
    ALLOCATIONS.with(Cell::get) - before
}

fn op() -> C2c {
    C2c {
        axis: 0,
        direction: Direction::Forward,
        normalisation: Normalisation::Backward,
    }
}

fn values(len: usize) -> Vec<Complex64> {
    (0..len)
        .map(|i| Complex64::new(i as f64, 1.0 - i as f64))
        .collect()
}

#[test]
fn the_counter_sees_a_small_allocation() {
    assert_eq!(
        allocations(|| drop(std::hint::black_box(Box::new(1_u8)))),
        1
    );
}

#[test]
fn a_warm_call_allocates_nothing_for_any_ownership_of_its_operand() {
    for n in [4, 64, N] {
        let mut engine = serial();
        let tensor = || -> Tensor { Tensor::new([n], &values(n)).unwrap().cast().unwrap() };
        let input = tensor();
        let mut destination = [tensor()];
        // The plan, one pooled block and the scratch of both ways to transform
        // exist after two calls of each.
        for _ in 0..2 {
            drop(apply(&op(), &mut engine, [&input]).unwrap());
            run_into(&op(), &mut engine, [&input], &mut destination).unwrap();
        }
        let borrowed = allocations(|| drop(apply(&op(), &mut engine, [&input]).unwrap()));
        let into = allocations(|| {
            run_into(&op(), &mut engine, [&input], &mut destination).unwrap();
        });
        let donated = allocations(|| drop(apply(&op(), &mut engine, [input]).unwrap()));
        assert_eq!((borrowed, into, donated), (0, 0, 0), "n = {n}");
    }
}

#[test]
fn a_strided_input_is_gathered_once_without_a_temporary() {
    let mut engine = serial();
    let buffer = hostbuf::Buffer::from(values(2 * N));
    let input: Tensor = Tensor::from_host_buffer(Layout::new(&[N], &[2], 0).unwrap(), buffer)
        .ok()
        .unwrap()
        .cast()
        .unwrap();
    drop(apply(&op(), &mut engine, [&input]).unwrap());
    let before = engine.usage();
    let count = allocations(|| drop(apply(&op(), &mut engine, [&input]).unwrap()));
    assert_eq!(count, 0);
    // One element movement per element: gathered into the output, not staged.
    let after = engine.usage();
    assert_eq!(after.packed - before.packed, N as u64);
    assert_eq!(after.staged, 0);
}

#[test]
fn a_donated_input_is_transformed_in_place() {
    let mut engine = serial();
    let input: Tensor = Tensor::new([N], &values(N)).unwrap().cast().unwrap();
    drop(apply(&op(), &mut engine, [&input]).unwrap());
    let ptr = input.map().unwrap().host::<Complex64>().unwrap().ptr();
    let mut output = None;
    let count = allocations(|| {
        output = Some(apply(&op(), &mut engine, [input]).unwrap());
    });
    assert_eq!(count, 0);
    // Nothing moved: no gather, no staged result, and the same address.
    assert_eq!((engine.usage().packed, engine.usage().staged), (0, 0));
    let output = output.unwrap();
    let guard = output.map().unwrap();
    assert_eq!(guard.host::<Complex64>().unwrap().ptr(), ptr);
}
