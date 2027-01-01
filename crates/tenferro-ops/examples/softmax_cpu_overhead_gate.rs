//! CPU overhead gate harness for the stage 2 `Softmax` row.
//!
//! Predeclared rules (section 14 of #3453):
//! - One process, one thread, release build, baseline target features, no
//!   `target-cpu` override. The harness process is pinned by the caller.
//! - The bare arm calls the same `strided-nn` `softmax_row_forward` kernel on
//!   the same f64 row with warm caller scratch and a fresh output `Vec`; the
//!   route arm calls `apply` with `Softmax::plain(0)`.
//! - 30 balanced blocks per case; order alternates inside each block. Each
//!   sample is the mean per call of one block. The reported difference is the
//!   median of the 30 paired per-call differences.
//! - A/A control is two identical bare arms. A run is valid when the median
//!   absolute A/A paired difference is at most `max(5 ns, 10% of the bare
//!   median)`; otherwise the gate reports INVALID, never PASS.
//! - Both arms take their input through `black_box`.
//! - Gate at n = 4: median(ours - bare) <= 60 ns.

use std::{
    alloc::{GlobalAlloc, Layout as AllocLayout, System},
    hint::black_box,
    mem::MaybeUninit,
    sync::atomic::{AtomicUsize, Ordering},
    time::Instant,
};
use strided_kernel::Exec;
use strided_nn::row::{
    softmax_row_forward, softmax_row_scratch_len, AxisShape, Map as RowMap, MaskRef, SoftmaxEntry,
    SoftmaxRow,
};
use tenferro_core::{op::apply, tensor::Tensor};
use tenferro_cpu::one_route::serial;
use tenferro_route_ops::Softmax;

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

const BEYOND_L2_LEN: usize = 262_144;

fn bare_call(
    values: &[f64],
    mask: Option<MaskRef<'_>>,
    spec: SoftmaxRow,
    shape: AxisShape,
    scratch: &mut [MaybeUninit<f64>],
) {
    let mut out = vec![MaybeUninit::<f64>::uninit(); values.len()];
    softmax_row_forward(
        spec,
        shape,
        black_box(values),
        mask,
        &mut out,
        scratch,
        Exec::serial(),
    )
    .unwrap();
    black_box(out);
}

fn ours_call(op: &Softmax, engine: &mut tenferro_core::engine::Engine, input: &Tensor) {
    let out = apply(op, engine, [black_box(input)]).unwrap();
    black_box(out);
}

fn ours_masked_call(
    op: &Softmax,
    engine: &mut tenferro_core::engine::Engine,
    input: &Tensor,
    mask: &Tensor,
) {
    let out = apply(op, engine, [black_box(input), black_box(mask)]).unwrap();
    black_box(out);
}

fn median(values: &mut [f64]) -> f64 {
    values.sort_by(|a, b| a.partial_cmp(b).unwrap());
    values[values.len() / 2]
}

#[allow(clippy::too_many_arguments)]
fn measure_row(
    label: &str,
    n: usize,
    reps: usize,
    warmup: usize,
    alloc_reps: usize,
    blocks: usize,
    gate_limit_ns: Option<f64>,
    mut run_ours: impl FnMut(),
    mut run_bare: impl FnMut(),
) -> String {
    for _ in 0..warmup {
        run_ours();
        run_bare();
    }
    let mut ours = Vec::with_capacity(blocks);
    let mut bare = Vec::with_capacity(blocks);
    let mut aa_a = Vec::with_capacity(blocks);
    let mut aa_b = Vec::with_capacity(blocks);
    println!("RAW case={label} length={n} block arm ours_ns bare_ns aa_a_ns aa_b_ns");
    for block in 0..blocks {
        let (a, b) = if block % 2 == 0 {
            let t = Instant::now();
            for _ in 0..reps {
                run_ours();
            }
            let a = t.elapsed().as_nanos() as f64 / reps as f64;
            let t = Instant::now();
            for _ in 0..reps {
                run_bare();
            }
            let b = t.elapsed().as_nanos() as f64 / reps as f64;
            (a, b)
        } else {
            let t = Instant::now();
            for _ in 0..reps {
                run_bare();
            }
            let b = t.elapsed().as_nanos() as f64 / reps as f64;
            let t = Instant::now();
            for _ in 0..reps {
                run_ours();
            }
            let a = t.elapsed().as_nanos() as f64 / reps as f64;
            (a, b)
        };
        let t = Instant::now();
        for _ in 0..reps {
            run_bare();
        }
        let aa1 = t.elapsed().as_nanos() as f64 / reps as f64;
        let t = Instant::now();
        for _ in 0..reps {
            run_bare();
        }
        let aa2 = t.elapsed().as_nanos() as f64 / reps as f64;
        println!(
            "RAW case={label} length={n} block={block} order={} ours_ns={a:.2} bare_ns={b:.2} aa_a_ns={aa1:.2} aa_b_ns={aa2:.2}",
            if block % 2 == 0 { "AB" } else { "BA" }
        );
        ours.push(a);
        bare.push(b);
        aa_a.push(aa1);
        aa_b.push(aa2);
    }
    let mut diffs: Vec<f64> = ours.iter().zip(&bare).map(|(a, b)| a - b).collect();
    let diff_median = median(&mut diffs);
    let mut aa_diffs: Vec<f64> = aa_a.iter().zip(&aa_b).map(|(a, b)| (a - b).abs()).collect();
    let aa_median_abs = median(&mut aa_diffs);
    let mut bare_copy = bare.clone();
    let bare_median = median(&mut bare_copy);
    let mut ours_copy = ours.clone();
    let ours_median = median(&mut ours_copy);
    let validity = (bare_median * 0.10).max(5.0);
    let valid = aa_median_abs <= validity;

    ALLOCS.store(0, Ordering::Relaxed);
    for _ in 0..alloc_reps {
        run_ours();
    }
    let ours_alloc = ALLOCS.load(Ordering::Relaxed) as f64 / alloc_reps as f64;
    ALLOCS.store(0, Ordering::Relaxed);
    for _ in 0..alloc_reps {
        run_bare();
    }
    let bare_alloc = ALLOCS.load(Ordering::Relaxed) as f64 / alloc_reps as f64;
    let gate = match (gate_limit_ns, valid) {
        (_, false) => "INVALID",
        (Some(limit), true) if diff_median <= limit => "PASS",
        (Some(_), true) => "FAIL",
        (None, true) => "REPORT",
    };
    let line = format!(
        "SUMMARY case={label} length={n} reps={reps} blocks={blocks} ours_median_ns={ours_median:.2} bare_median_ns={bare_median:.2} diff_median_ns={diff_median:.2} aa_median_abs_ns={aa_median_abs:.2} aa_limit_ns={validity:.2} valid={valid} ours_alloc_per_call={ours_alloc:.2} bare_alloc_per_call={bare_alloc:.2} gate={gate}"
    );
    println!("{line}");
    line
}

fn main() {
    let blocks = 30usize;
    let op = Softmax::plain(0);
    let spec = SoftmaxRow { log: false };
    let mut decision = Vec::new();
    for n in [4usize, 64, 1024, 16384, BEYOND_L2_LEN] {
        let (reps, warmup, alloc_reps) = match n {
            4 => (2000, 200, 100),
            64 => (300, 200, 100),
            1024 => (50, 50, 50),
            16384 => (10, 10, 10),
            _ => (3, 3, 5),
        };
        let values: Vec<f64> = (0..n).map(|i| i as f64 * 0.5 + 1.0).collect();
        let input: Tensor = Tensor::new([n], &values).unwrap().cast().unwrap();
        let mut engine = serial();
        let shape = AxisShape {
            inner: 1,
            axis_len: n,
            outer: 1,
        };
        let budget = Exec::serial().budget().get();
        let scratch_len =
            softmax_row_scratch_len::<f64>(spec, shape, SoftmaxEntry::Forward, budget);
        let mut scratch = vec![MaybeUninit::<f64>::uninit(); scratch_len];
        let gate_limit = if n == 4 { Some(60.0) } else { None };
        decision.push(measure_row(
            "softmax",
            n,
            reps,
            warmup,
            alloc_reps,
            blocks,
            gate_limit,
            || ours_call(&op, &mut engine, &input),
            || bare_call(&values, None, spec, shape, &mut scratch),
        ));
    }

    // Strided-input case taking the fallback path (n = 64, stride = 2).
    {
        let n = 64usize;
        let full_values: Vec<f64> = (0..n * 2).map(|i| i as f64 * 0.5 + 1.0).collect();
        let compact_values: Vec<f64> = full_values.iter().step_by(2).copied().collect();
        let base: Tensor = Tensor::new([n * 2], &full_values).unwrap().cast().unwrap();
        let strided = base.slice(0, 0..n * 2, 2).unwrap();
        let mut engine = serial();
        let shape = AxisShape {
            inner: 1,
            axis_len: n,
            outer: 1,
        };
        let budget = Exec::serial().budget().get();
        let scratch_len =
            softmax_row_scratch_len::<f64>(spec, shape, SoftmaxEntry::Forward, budget);
        let mut scratch = vec![MaybeUninit::<f64>::uninit(); scratch_len];
        decision.push(measure_row(
            "softmax_strided_in",
            n,
            300,
            200,
            100,
            blocks,
            None,
            || ours_call(&op, &mut engine, &strided),
            || bare_call(&compact_values, None, spec, shape, &mut scratch),
        ));
    }

    // Masked case taking the fallback path (n = 64, Softmax::masked(0)).
    {
        let n = 64usize;
        let masked_op = Softmax::masked(0);
        let values: Vec<f64> = (0..n).map(|i| i as f64 * 0.5 + 1.0).collect();
        let mask_bools: Vec<bool> = (0..n).map(|i| i % 4 != 0).collect();
        let mask_bytes: Vec<u8> = mask_bools.iter().map(|&b| u8::from(b)).collect();
        let input: Tensor = Tensor::new([n], &values).unwrap().cast().unwrap();
        let mask: Tensor = Tensor::new([n], &mask_bools).unwrap().cast().unwrap();
        let mut engine = serial();
        let shape = AxisShape {
            inner: 1,
            axis_len: n,
            outer: 1,
        };
        let budget = Exec::serial().budget().get();
        let scratch_len =
            softmax_row_scratch_len::<f64>(spec, shape, SoftmaxEntry::Forward, budget);
        let mut scratch = vec![MaybeUninit::<f64>::uninit(); scratch_len];
        decision.push(measure_row(
            "softmax_masked",
            n,
            300,
            200,
            100,
            blocks,
            None,
            || ours_masked_call(&masked_op, &mut engine, &input, &mask),
            || {
                let mask_ref = MaskRef {
                    data: black_box(&mask_bytes),
                    inner: RowMap::Linear(0),
                    axis_stride: 1,
                    outer: RowMap::Linear(0),
                };
                bare_call(&values, Some(mask_ref), spec, shape, &mut scratch);
            },
        ));
    }

    println!("DECISION");
    for line in decision {
        println!("{line}");
    }
}
