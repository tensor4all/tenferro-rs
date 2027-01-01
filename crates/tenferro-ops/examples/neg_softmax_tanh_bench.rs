//! Paired CPU measurement harness for `y = -softmax(tanh(x), axis)`
//! (`tenferro-rs#3138` M2 slice 1).
//!
//! Compares:
//! - `fused`: `apply(&NegSoftmaxTanh::new(axis), ...)` (1 op/kernel entry, 0
//!   full-size intermediates; schedule estimate 1R+1W for on-chip rows).
//! - `composite`: `Map(Tanh)` -> `Softmax::plain(axis)` -> `Map(Neg)` (3
//!   op/kernel entries, 2 full-size intermediates; schedule estimate 3R+3W or
//!   higher).
//!
//! Note: the `est. mem passes` column reports schedule estimates, not hardware
//! DRAM counter measurements. For tiled shapes (`inner > 1`), `1R+1W` assumes
//! the active column block stays cache-resident; at low thread counts the
//! serial minimum block (`ROW_MIN_BLOCK_BYTES`) can exceed the nominal `2 MiB`
//! budget, spilling intermediate passes to lower cache or DRAM.
//!
//! Run in release mode with baseline target features:
//! ```text
//! env -u RUSTFLAGS -u CARGO_ENCODED_RUSTFLAGS cargo run --release --locked \
//!     -p tenferro-ops --example neg_softmax_tanh_bench
//! ```

use std::{
    alloc::{GlobalAlloc, Layout as AllocLayout, System},
    hint::black_box,
    sync::atomic::{AtomicUsize, Ordering},
    time::Instant,
};

use tenferro_core::{layout::Layout, op::apply, tensor::Tensor};
use tenferro_cpu::{
    one_route::{engine as pool_engine, serial},
    threadteam::Pool,
};
use tenferro_route_ops::{Map, NegSoftmaxTanh, Softmax, UnaryOp};

struct CountingAlloc;
static ALLOCS: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: AllocLayout) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: AllocLayout) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: AllocLayout, new_size: usize) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: AllocLayout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn make_engine(threads: usize) -> tenferro_core::engine::Engine {
    if threads <= 1 {
        return serial();
    }
    let pool = Pool::builder()
        .threads(threads)
        .build()
        .expect("threadteam pool");
    pool_engine(pool)
}

fn fused_call(op: &NegSoftmaxTanh, engine: &mut tenferro_core::engine::Engine, input: &Tensor) {
    let out = apply(op, engine, [black_box(input)]).unwrap();
    black_box(out);
}

fn composite_call(
    tanh_op: &Map,
    sm_op: &Softmax,
    neg_op: &Map,
    engine: &mut tenferro_core::engine::Engine,
    input: &Tensor,
) {
    let t = apply(tanh_op, engine, [black_box(input)]).unwrap();
    let s = apply(sm_op, engine, [&t]).unwrap();
    let y = apply(neg_op, engine, [&s]).unwrap();
    black_box(y);
}

fn median(values: &mut [f64]) -> f64 {
    values.sort_by(|a, b| a.partial_cmp(b).unwrap());
    values[values.len() / 2]
}

struct Case {
    label: &'static str,
    shape: &'static [usize],
    axis: usize,
    f64_only: bool,
    reps: usize,
    passes_fused: &'static str,
    passes_comp: &'static str,
}

fn run_case<T: Copy + tenferro_core::tensor::Element>(
    dtype_name: &str,
    case: &Case,
    threads: usize,
    data: Vec<T>,
) {
    let blocks = 20usize;
    let reps = case.reps;
    let input = Tensor::from_host_buffer(Layout::compact(case.shape).unwrap(), data.into())
        .ok()
        .unwrap()
        .into_dyn();
    let fused_op = NegSoftmaxTanh::new(case.axis);
    let tanh_op = Map::unary(UnaryOp::Tanh);
    let sm_op = Softmax::plain(case.axis);
    let neg_op = Map::unary(UnaryOp::Neg);

    let mut engine = make_engine(threads);
    for _ in 0..5 {
        fused_call(&fused_op, &mut engine, &input);
        composite_call(&tanh_op, &sm_op, &neg_op, &mut engine, &input);
    }

    let mut fused_us = Vec::with_capacity(blocks);
    let mut comp_us = Vec::with_capacity(blocks);
    let mut aa_a = Vec::with_capacity(blocks);
    let mut aa_b = Vec::with_capacity(blocks);

    for block in 0..blocks {
        let (f, c) = if block % 2 == 0 {
            let t = Instant::now();
            for _ in 0..reps {
                fused_call(&fused_op, &mut engine, &input);
            }
            let f = t.elapsed().as_nanos() as f64 / (reps as f64 * 1000.0);
            let t = Instant::now();
            for _ in 0..reps {
                composite_call(&tanh_op, &sm_op, &neg_op, &mut engine, &input);
            }
            let c = t.elapsed().as_nanos() as f64 / (reps as f64 * 1000.0);
            (f, c)
        } else {
            let t = Instant::now();
            for _ in 0..reps {
                composite_call(&tanh_op, &sm_op, &neg_op, &mut engine, &input);
            }
            let c = t.elapsed().as_nanos() as f64 / (reps as f64 * 1000.0);
            let t = Instant::now();
            for _ in 0..reps {
                fused_call(&fused_op, &mut engine, &input);
            }
            let f = t.elapsed().as_nanos() as f64 / (reps as f64 * 1000.0);
            (f, c)
        };
        let t = Instant::now();
        for _ in 0..reps {
            fused_call(&fused_op, &mut engine, &input);
        }
        let a1 = t.elapsed().as_nanos() as f64 / (reps as f64 * 1000.0);
        let t = Instant::now();
        for _ in 0..reps {
            fused_call(&fused_op, &mut engine, &input);
        }
        let a2 = t.elapsed().as_nanos() as f64 / (reps as f64 * 1000.0);
        fused_us.push(f);
        comp_us.push(c);
        aa_a.push(a1);
        aa_b.push(a2);
    }

    let fused_med = median(&mut fused_us.clone());
    let comp_med = median(&mut comp_us.clone());
    let mut aa_diffs: Vec<f64> = aa_a.iter().zip(&aa_b).map(|(a, b)| (a - b).abs()).collect();
    let aa_med = median(&mut aa_diffs);
    let speedup = comp_med / fused_med;

    ALLOCS.store(0, Ordering::Relaxed);
    for _ in 0..10 {
        fused_call(&fused_op, &mut engine, &input);
    }
    let fused_alloc = ALLOCS.load(Ordering::Relaxed) as f64 / 10.0;

    ALLOCS.store(0, Ordering::Relaxed);
    for _ in 0..10 {
        composite_call(&tanh_op, &sm_op, &neg_op, &mut engine, &input);
    }
    let comp_alloc = ALLOCS.load(Ordering::Relaxed) as f64 / 10.0;

    println!(
        "| `{dtype_name}` | `{}` | {} | {} | {:.1} | {:.1} | {:.2}x | {:.2} | 1 vs 3 | {} vs {} | {:.1} vs {:.1} |",
        case.label,
        case.axis,
        threads,
        fused_med,
        comp_med,
        speedup,
        aa_med,
        case.passes_fused,
        case.passes_comp,
        fused_alloc,
        comp_alloc,
    );
}

fn main() {
    let cases = [
        Case {
            label: "64x1024",
            shape: &[64, 1024],
            axis: 0,
            f64_only: false,
            reps: 30,
            passes_fused: "1R+1W",
            passes_comp: "3R+3W",
        },
        Case {
            label: "1024x1024",
            shape: &[1024, 1024],
            axis: 0,
            f64_only: false,
            reps: 5,
            passes_fused: "1R+1W",
            passes_comp: "3R+3W",
        },
        Case {
            label: "4096x256",
            shape: &[4096, 256],
            axis: 0,
            f64_only: false,
            reps: 5,
            passes_fused: "1R+1W",
            passes_comp: "3R+3W",
        },
        Case {
            label: "1048576 (long)",
            shape: &[1_048_576],
            axis: 0,
            f64_only: false,
            reps: 5,
            passes_fused: "1Rx+2Ry+3Wy",
            passes_comp: "4R+4W",
        },
        Case {
            label: "1024x1024 (tiled)",
            shape: &[1024, 1024],
            axis: 1,
            f64_only: false,
            reps: 5,
            passes_fused: "1R+1W* (tiled, if cache-resident)",
            passes_comp: "3R+3W",
        },
        Case {
            label: "256x4096 (tiled long)",
            shape: &[256, 4096],
            axis: 1,
            f64_only: true,
            reps: 5,
            passes_fused: "1R+1W* (tiled, if cache-resident)",
            passes_comp: "3R+3W",
        },
    ];

    println!("| dtype | shape | axis | threads | fused (µs) | composite (µs) | speedup | A/A (µs) | op entries | est. mem passes | allocs/call |");
    println!("|---|---|---:|---:|---:|---:|---:|---:|---|---|---|");

    for threads in [1usize, 4, 8] {
        for case in &cases {
            let n: usize = case.shape.iter().product();
            let data64: Vec<f64> = (0..n).map(|i| ((i % 257) as f64 - 128.0) * 0.02).collect();
            run_case("f64", case, threads, data64);
            if !case.f64_only {
                let data32: Vec<f32> = (0..n).map(|i| ((i % 257) as f32 - 128.0) * 0.02).collect();
                run_case("f32", case, threads, data32);
            }
        }
    }
}
