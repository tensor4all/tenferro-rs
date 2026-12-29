//! CPU overhead gate harness for the stage 1 C64 C2C FFT (#3454 measurement 1).
//!
//! Predeclared rules:
//! - One process, one thread, release build, baseline target features, no
//!   `target-cpu` override. The harness process is pinned by the caller.
//! - The gate compares against a bare arm that copies the same prebuilt compact
//!   input into its fresh output `Vec`, with the same provider plan, warm
//!   scratch, output ownership, allocation and drop policy. A constant-fill
//!   bare arm is measured and reported next to it for continuity only; it is
//!   not used by the gate.
//! - One run measures both native block-pool variants at n = 4, 64 and 1024:
//!   the default `Arc<Block>` pool and the earlier intrusive-count pool
//!   (`HostPool::new_intrusive`). Within each block the three measured arms
//!   (intrusive, arc, bare) run in forward or reverse order alternately.
//! - 30 balanced blocks per length. Each sample is the mean per call of one
//!   block. Each variant's difference to bare and the arc-minus-intrusive
//!   difference are the medians of the 30 paired per-call differences.
//! - A/A control is two identical bare arms. A run is valid when the median
//!   absolute A/A paired difference is at most `max(5 ns, 10% of the bare
//!   median)`; otherwise rerun once and retain both attempts.
//! - Gate at n = 4: median(ours - bare) <= 60 ns for each variant. The pool
//!   decision at n = 4: Arc goes in when median(arc - intrusive) <= 5 ns,
//!   otherwise the intrusive count stays.

use num_complex::Complex64;
use rustfft::{Fft, FftPlanner};
use std::{
    alloc::{GlobalAlloc, Layout as AllocLayout, System},
    sync::atomic::{AtomicUsize, Ordering},
    time::Instant,
};
use tenferro_core::{op::apply, storage::HostPool, tensor::Tensor};
use tenferro_cpu::one_route::serial;
use tenferro_one_route_fft::{C2c, Normalisation};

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

fn bare_call(values: &[Complex64], plan: &std::sync::Arc<dyn Fft<f64>>, scratch: &mut [Complex64]) {
    let mut data = values.to_vec();
    plan.process_with_scratch(&mut data, scratch);
    std::hint::black_box(data);
}

fn constant_call(n: usize, plan: &std::sync::Arc<dyn Fft<f64>>, scratch: &mut [Complex64]) {
    let mut data = vec![Complex64::new(1.0, 0.5); n];
    plan.process_with_scratch(&mut data, scratch);
    std::hint::black_box(data);
}

fn ours_call(op: &C2c, engine: &mut tenferro_core::engine::Engine, input: &Tensor) {
    let out = apply(op, engine, &[input]).unwrap();
    std::hint::black_box(out);
}

fn median(values: &mut [f64]) -> f64 {
    values.sort_by(|a, b| a.partial_cmp(b).unwrap());
    values[values.len() / 2]
}

struct Samples<'a> {
    ours: &'a [f64],
    bare: &'a [f64],
    constant: &'a [f64],
    aa_a: &'a [f64],
    aa_b: &'a [f64],
    ours_alloc: f64,
    bare_alloc: f64,
    constant_alloc: f64,
}

fn summary_line(
    n: usize,
    variant: &str,
    reps: usize,
    blocks: usize,
    samples: &Samples<'_>,
) -> (String, f64, f64) {
    let mut diffs: Vec<f64> = samples
        .ours
        .iter()
        .zip(samples.bare)
        .map(|(a, b)| a - b)
        .collect();
    let diff_median = median(&mut diffs);
    let mut constant_diffs: Vec<f64> = samples
        .ours
        .iter()
        .zip(samples.constant)
        .map(|(a, c)| a - c)
        .collect();
    let constant_diff_median = median(&mut constant_diffs);
    let mut constant_copy = samples.constant.to_vec();
    let constant_median = median(&mut constant_copy);
    let mut aa_diffs: Vec<f64> = samples
        .aa_a
        .iter()
        .zip(samples.aa_b)
        .map(|(a, b)| (a - b).abs())
        .collect();
    let aa_median_abs = median(&mut aa_diffs);
    let mut bare_copy = samples.bare.to_vec();
    let bare_median = median(&mut bare_copy);
    let mut ours_copy = samples.ours.to_vec();
    let ours_median = median(&mut ours_copy);
    let validity = (bare_median * 0.10).max(5.0);
    let valid = aa_median_abs <= validity;
    let gate = if n == 4 {
        if diff_median <= 60.0 {
            "PASS"
        } else {
            "FAIL"
        }
    } else {
        "REPORT"
    };
    let line = format!(
        "SUMMARY length={n} variant={variant} reps={reps} blocks={blocks} ours_median_ns={ours_median:.2} bare_median_ns={bare_median:.2} diff_median_ns={diff_median:.2} constant_median_ns={constant_median:.2} constant_diff_median_ns={constant_diff_median:.2} aa_median_abs_ns={aa_median_abs:.2} aa_limit_ns={validity:.2} valid={valid} ours_alloc_per_call={:.2} bare_alloc_per_call={:.2} constant_alloc_per_call={:.2} gate={gate}",
        samples.ours_alloc, samples.bare_alloc, samples.constant_alloc
    );
    (line, ours_median, diff_median)
}

fn main() {
    let blocks = 30usize;
    let mut decision = Vec::new();
    for n in [4usize, 64, 1024] {
        let reps = match n {
            4 => 2000,
            64 => 300,
            _ => 20,
        };
        let values = vec![Complex64::new(1.0, 0.5); n];
        let input: Tensor = Tensor::new([n], &values).unwrap().cast().unwrap();
        let mut intrusive_engine = serial().with_host_pool(HostPool::new_intrusive(1 << 20));
        let mut arc_engine = serial().with_host_pool(HostPool::new(1 << 20));
        let op = C2c {
            axis: -1,
            inverse: false,
            normalisation: Normalisation::Backward,
        };
        let plan = FftPlanner::<f64>::new().plan_fft_forward(n);
        let mut scratch = vec![Complex64::default(); plan.get_inplace_scratch_len()];

        for _ in 0..200 {
            ours_call(&op, &mut intrusive_engine, &input);
            ours_call(&op, &mut arc_engine, &input);
            bare_call(&values, &plan, &mut scratch);
            constant_call(n, &plan, &mut scratch);
        }

        let mut intrusive = Vec::with_capacity(blocks);
        let mut arc = Vec::with_capacity(blocks);
        let mut bare = Vec::with_capacity(blocks);
        let mut constant = Vec::with_capacity(blocks);
        let mut aa_a = Vec::with_capacity(blocks);
        let mut aa_b = Vec::with_capacity(blocks);
        println!(
            "RAW length={n} block arm variant order ours_ns bare_ns constant_ns aa_a_ns aa_b_ns"
        );
        for block in 0..blocks {
            let (i, a, b) = if block % 2 == 0 {
                let t = Instant::now();
                for _ in 0..reps {
                    ours_call(&op, &mut intrusive_engine, &input);
                }
                let i = t.elapsed().as_nanos() as f64 / reps as f64;
                let t = Instant::now();
                for _ in 0..reps {
                    ours_call(&op, &mut arc_engine, &input);
                }
                let a = t.elapsed().as_nanos() as f64 / reps as f64;
                let t = Instant::now();
                for _ in 0..reps {
                    bare_call(&values, &plan, &mut scratch);
                }
                let b = t.elapsed().as_nanos() as f64 / reps as f64;
                (i, a, b)
            } else {
                let t = Instant::now();
                for _ in 0..reps {
                    bare_call(&values, &plan, &mut scratch);
                }
                let b = t.elapsed().as_nanos() as f64 / reps as f64;
                let t = Instant::now();
                for _ in 0..reps {
                    ours_call(&op, &mut arc_engine, &input);
                }
                let a = t.elapsed().as_nanos() as f64 / reps as f64;
                let t = Instant::now();
                for _ in 0..reps {
                    ours_call(&op, &mut intrusive_engine, &input);
                }
                let i = t.elapsed().as_nanos() as f64 / reps as f64;
                (i, a, b)
            };
            let order = if block % 2 == 0 { "IAB" } else { "BAI" };
            let t = Instant::now();
            for _ in 0..reps {
                bare_call(&values, &plan, &mut scratch);
            }
            let aa1 = t.elapsed().as_nanos() as f64 / reps as f64;
            let t = Instant::now();
            for _ in 0..reps {
                bare_call(&values, &plan, &mut scratch);
            }
            let aa2 = t.elapsed().as_nanos() as f64 / reps as f64;
            let t = Instant::now();
            for _ in 0..reps {
                constant_call(n, &plan, &mut scratch);
            }
            let c = t.elapsed().as_nanos() as f64 / reps as f64;
            println!(
                "RAW length={n} block={block} variant=intrusive order={order} ours_ns={i:.2} bare_ns={b:.2} constant_ns={c:.2} aa_a_ns={aa1:.2} aa_b_ns={aa2:.2}"
            );
            println!(
                "RAW length={n} block={block} variant=arc order={order} ours_ns={a:.2} bare_ns={b:.2} constant_ns={c:.2} aa_a_ns={aa1:.2} aa_b_ns={aa2:.2}"
            );
            intrusive.push(i);
            arc.push(a);
            bare.push(b);
            constant.push(c);
            aa_a.push(aa1);
            aa_b.push(aa2);
        }

        ALLOCS.store(0, Ordering::Relaxed);
        for _ in 0..100 {
            ours_call(&op, &mut intrusive_engine, &input);
        }
        let intrusive_alloc = ALLOCS.load(Ordering::Relaxed) as f64 / 100.0;
        ALLOCS.store(0, Ordering::Relaxed);
        for _ in 0..100 {
            ours_call(&op, &mut arc_engine, &input);
        }
        let arc_alloc = ALLOCS.load(Ordering::Relaxed) as f64 / 100.0;
        ALLOCS.store(0, Ordering::Relaxed);
        for _ in 0..100 {
            bare_call(&values, &plan, &mut scratch);
        }
        let bare_alloc = ALLOCS.load(Ordering::Relaxed) as f64 / 100.0;
        ALLOCS.store(0, Ordering::Relaxed);
        for _ in 0..100 {
            constant_call(n, &plan, &mut scratch);
        }
        let constant_alloc = ALLOCS.load(Ordering::Relaxed) as f64 / 100.0;

        let intrusive_samples = Samples {
            ours: &intrusive,
            bare: &bare,
            constant: &constant,
            aa_a: &aa_a,
            aa_b: &aa_b,
            ours_alloc: intrusive_alloc,
            bare_alloc,
            constant_alloc,
        };
        let (intrusive_line, intrusive_median, _) =
            summary_line(n, "intrusive", reps, blocks, &intrusive_samples);
        let arc_samples = Samples {
            ours: &arc,
            bare: &bare,
            constant: &constant,
            aa_a: &aa_a,
            aa_b: &aa_b,
            ours_alloc: arc_alloc,
            bare_alloc,
            constant_alloc,
        };
        let (arc_line, arc_median, _) = summary_line(n, "arc", reps, blocks, &arc_samples);
        let mut variant_diffs: Vec<f64> = arc.iter().zip(&intrusive).map(|(a, i)| a - i).collect();
        let variant_diff_median = median(&mut variant_diffs);
        let variant_median_delta = arc_median - intrusive_median;
        let decision_text = if n == 4 {
            if variant_diff_median <= 5.0 {
                "ARC"
            } else {
                "INTRUSIVE"
            }
        } else {
            "REPORT"
        };
        let variant_line = format!(
            "VARIANT length={n} intrusive_median_ns={intrusive_median:.2} arc_median_ns={arc_median:.2} arc_minus_intrusive_diff_median_ns={variant_diff_median:.2} arc_minus_intrusive_median_delta_ns={variant_median_delta:.2} limit_ns={:.2} decision={decision_text}",
            if n == 4 { 5.0 } else { 0.0 }
        );
        println!("{intrusive_line}");
        println!("{arc_line}");
        println!("{variant_line}");
        decision.push(intrusive_line);
        decision.push(arc_line);
        decision.push(variant_line);
    }
    println!("DECISION");
    for line in decision {
        println!("{line}");
    }
}
