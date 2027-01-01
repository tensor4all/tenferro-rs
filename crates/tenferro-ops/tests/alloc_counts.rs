//! Thread-scoped allocation count assertions for the five one-route fast-path
//! ops (`Reduce`, `Slice`, `Reshape`, `Softmax`, `Norm`).
//!
//! Guards owner condition 3 (0 heap allocations per warm call for `Reduce` and
//! `Slice`, plus `Reshape`, `Softmax`, and `Norm`).

use std::{
    alloc::{GlobalAlloc, Layout as AllocLayout, System},
    cell::Cell,
    hint::black_box,
};

use tenferro_core::{op::apply, tensor::Tensor};
use tenferro_cpu::one_route::serial;
use tenferro_route_ops::{Norm, Reduce, ReduceKind, Reshape, Slice, Softmax};

thread_local! {
    static COUNTING: Cell<bool> = const { Cell::new(false) };
    static THREAD_ALLOCS: Cell<usize> = const { Cell::new(0) };
}

struct ThreadCountingAlloc;

unsafe impl GlobalAlloc for ThreadCountingAlloc {
    unsafe fn alloc(&self, layout: AllocLayout) -> *mut u8 {
        COUNTING.with(|active| {
            if active.get() {
                THREAD_ALLOCS.with(|c| c.set(c.get() + 1));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: AllocLayout) -> *mut u8 {
        COUNTING.with(|active| {
            if active.get() {
                THREAD_ALLOCS.with(|c| c.set(c.get() + 1));
            }
        });
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: AllocLayout, new_size: usize) -> *mut u8 {
        COUNTING.with(|active| {
            if active.get() {
                THREAD_ALLOCS.with(|c| c.set(c.get() + 1));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: AllocLayout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: ThreadCountingAlloc = ThreadCountingAlloc;

fn count_allocs(mut f: impl FnMut()) -> usize {
    THREAD_ALLOCS.with(|c| c.set(0));
    COUNTING.with(|active| active.set(true));
    f();
    COUNTING.with(|active| active.set(false));
    THREAD_ALLOCS.with(Cell::get)
}

fn make_vec(n: usize) -> Tensor {
    let values: Vec<f64> = (0..n).map(|i| i as f64 * 0.5 + 1.0).collect();
    Tensor::new([n], &values).unwrap().into_dyn()
}

#[test]
fn reduce_warm_calls_make_zero_heap_allocations() {
    let mut engine = serial();
    for n in [4usize, 64, 1024, 16384] {
        let x = make_vec(n);
        for op in [
            Reduce::new(ReduceKind::Sum, [0]),
            Reduce::new(ReduceKind::Sum, [0]).with_keepdims(true),
            Reduce::new(ReduceKind::Mean, [0]),
            Reduce::new(ReduceKind::Max, [0]),
            Reduce::new(ReduceKind::Min, [0]),
            Reduce::new(ReduceKind::Prod, [0]),
            Reduce::new(ReduceKind::SumSquares, [0]),
        ] {
            for _ in 0..4 {
                let out = apply(&op, &mut engine, [black_box(&x)]).unwrap();
                black_box(out);
            }
            let allocs = count_allocs(|| {
                for _ in 0..50 {
                    let out = apply(&op, &mut engine, [black_box(&x)]).unwrap();
                    black_box(out);
                }
            });
            assert_eq!(
                allocs,
                0,
                "Reduce({:?}, keepdims={}) n={n} allocated {allocs} times over 50 warm calls",
                op.kind(),
                op.keeps_dims()
            );
        }
    }
}

#[test]
fn slice_warm_calls_make_zero_heap_allocations() {
    let mut engine = serial();
    // Rank-1 direct small-copy (out_len <= 1024) and cached plan (out_len > 1024).
    for n in [4usize, 64, 1024, 4096, 16384] {
        let x = make_vec(n);
        let op = Slice::new([0], [n], [2]);
        for _ in 0..4 {
            let out = apply(&op, &mut engine, [black_box(&x)]).unwrap();
            black_box(out);
        }
        let allocs = count_allocs(|| {
            for _ in 0..50 {
                let out = apply(&op, &mut engine, [black_box(&x)]).unwrap();
                black_box(out);
            }
        });
        assert_eq!(
            allocs, 0,
            "Slice 1D n={n} allocated {allocs} times over 50 warm calls"
        );
    }

    // Rank-2 cached plan.
    let vals: Vec<f64> = (0..64).map(|i| i as f64).collect();
    let mat = Tensor::new([8, 8], &vals).unwrap().into_dyn();
    let op2d = Slice::new([1, 0], [7, 8], [2, 2]);
    for _ in 0..4 {
        let out = apply(&op2d, &mut engine, [black_box(&mat)]).unwrap();
        black_box(out);
    }
    let allocs = count_allocs(|| {
        for _ in 0..50 {
            let out = apply(&op2d, &mut engine, [black_box(&mat)]).unwrap();
            black_box(out);
        }
    });
    assert_eq!(
        allocs, 0,
        "Slice 2D allocated {allocs} times over 50 warm calls"
    );
}

#[test]
fn reshape_softmax_norm_warm_calls_make_zero_heap_allocations() {
    let mut engine = serial();
    for n in [4usize, 64, 1024, 4096] {
        let x = make_vec(n);
        let reshape = Reshape::new([2, n / 2]);
        for _ in 0..4 {
            let out = apply(&reshape, &mut engine, [black_box(&x)]).unwrap();
            black_box(out);
        }
        let allocs = count_allocs(|| {
            for _ in 0..50 {
                let out = apply(&reshape, &mut engine, [black_box(&x)]).unwrap();
                black_box(out);
            }
        });
        assert_eq!(
            allocs, 0,
            "Reshape n={n} allocated {allocs} times over 50 warm calls"
        );

        for sm in [Softmax::plain(0), Softmax::log(0)] {
            for _ in 0..4 {
                let out = apply(&sm, &mut engine, [black_box(&x)]).unwrap();
                black_box(out);
            }
            let allocs = count_allocs(|| {
                for _ in 0..50 {
                    let out = apply(&sm, &mut engine, [black_box(&x)]).unwrap();
                    black_box(out);
                }
            });
            assert_eq!(
                allocs,
                0,
                "Softmax(log={}) n={n} allocated {allocs} times over 50 warm calls",
                sm.is_log()
            );
        }

        for norm in [Norm::layer(0, 1e-5), Norm::rms(0, 1e-5)] {
            for _ in 0..4 {
                let out = apply(&norm, &mut engine, [black_box(&x)]).unwrap();
                black_box(out);
            }
            let allocs = count_allocs(|| {
                for _ in 0..50 {
                    let out = apply(&norm, &mut engine, [black_box(&x)]).unwrap();
                    black_box(out);
                }
            });
            assert_eq!(
                allocs,
                0,
                "Norm(center={}) n={n} allocated {allocs} times over 50 warm calls",
                norm.is_centered()
            );
        }
    }
}
