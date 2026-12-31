//! CPU overhead gate harness for the stage 2 `MatMul` contraction.
//!
//! Predeclared rules (section 14 of #3453):
//! - One process, one thread, release build, baseline target features, no
//!   `target-cpu` override. The harness process is pinned by the caller.
//! - The bare arm allocates its fresh output `Vec` and runs the same prepared
//!   `cpueinsum::BinaryPlan` on the same 2x2 f64 inputs with the serial token;
//!   the route arm calls `apply` with `MatMul`.
//! - 30 balanced blocks per length; order alternates inside each block. Each
//!   sample is the mean per call of one block. The reported difference is the
//!   median of the 30 paired per-call differences.
//! - A/A control is two identical bare arms. A run is valid when the median
//!   absolute A/A paired difference is at most `max(5 ns, 10% of the bare
//!   median)`; otherwise the gate reports INVALID, never PASS.
//! - Both arms take their input through `black_box`.
//! - Gate at n = 2: median(ours - bare) <= 60 ns.

use cpueinsum::tcontract::api::{
    DType as ContractDType, DotGeneral as ContractDotGeneral, LayoutSpec, OperandSpec, Problem,
};
use cpueinsum::tcontract::{FaerLimit, PlanConfig, SliceAccumulationSource};
use cpueinsum::{BinaryPlan, Exec as ContractExec};
use std::{
    alloc::{GlobalAlloc, Layout as AllocLayout, System},
    hint::black_box,
    mem::MaybeUninit,
    sync::atomic::{AtomicUsize, Ordering},
    time::Instant,
};
use tenferro_core::{op::apply, tensor::Tensor};
use tenferro_cpu::one_route::serial;
use tenferro_route_ops::MatMul;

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

fn bare_plan() -> BinaryPlan<f64> {
    let layout =
        || OperandSpec::new(LayoutSpec::new(&[2, 2], &[1, 2], 0).expect("valid matrix layout"));
    let problem = Problem::from_dot_general(
        ContractDType::F64,
        layout(),
        layout(),
        layout(),
        &ContractDotGeneral::new(&[1], &[0], &[], &[]),
    )
    .expect("valid 2x2 problem");
    let config = PlanConfig {
        faer_limit: FaerLimit::NONE,
        ..PlanConfig::default()
    };
    BinaryPlan::<f64>::new(&problem, &config).expect("valid 2x2 plan")
}

fn bare_call(plan: &BinaryPlan<f64>, exec: &mut ContractExec<'_>, a: &[f64], b: &[f64]) {
    let mut out = vec![MaybeUninit::<f64>::uninit(); 4];
    let _ = plan
        .execute_uninit_slices(
            exec,
            1.0,
            (black_box(a), 0),
            (black_box(b), 0),
            0.0,
            SliceAccumulationSource::Absent,
            (&mut out, 0),
        )
        .expect("bare contraction");
    black_box(out);
}

fn ours_call(op: &MatMul, engine: &mut tenferro_core::engine::Engine, a: &Tensor, b: &Tensor) {
    let out = apply(op, engine, [black_box(a), black_box(b)]).expect("route contraction");
    black_box(out);
}

fn median(values: &mut [f64]) -> f64 {
    values.sort_by(|a, b| a.partial_cmp(b).unwrap());
    values[values.len() / 2]
}

fn main() {
    let blocks = 30usize;
    let n = 2usize;
    let reps = 2000usize;
    let a_values = [1.0_f64, 3.0, 2.0, 4.0];
    let b_values = [1.0_f64, 0.0, 0.0, 1.0];
    let a: Tensor = Tensor::new([n, n], &a_values)
        .expect("input tensor")
        .cast()
        .expect("dynamic tensor");
    let b: Tensor = Tensor::new([n, n], &b_values)
        .expect("input tensor")
        .cast()
        .expect("dynamic tensor");
    let op = MatMul;
    let plan = bare_plan();
    let mut bare_exec = ContractExec::serial();
    let mut engine = serial();
    for _ in 0..200 {
        ours_call(&op, &mut engine, &a, &b);
        bare_call(&plan, &mut bare_exec, &a_values, &b_values);
    }

    let mut ours = Vec::with_capacity(blocks);
    let mut bare = Vec::with_capacity(blocks);
    let mut aa_a = Vec::with_capacity(blocks);
    let mut aa_b = Vec::with_capacity(blocks);
    println!("RAW length={n} block arm ours_ns bare_ns aa_a_ns aa_b_ns");
    for block in 0..blocks {
        let (a_ns, b_ns) = if block % 2 == 0 {
            let t = Instant::now();
            for _ in 0..reps {
                ours_call(&op, &mut engine, &a, &b);
            }
            let a_ns = t.elapsed().as_nanos() as f64 / reps as f64;
            let t = Instant::now();
            for _ in 0..reps {
                bare_call(&plan, &mut bare_exec, &a_values, &b_values);
            }
            let b_ns = t.elapsed().as_nanos() as f64 / reps as f64;
            (a_ns, b_ns)
        } else {
            let t = Instant::now();
            for _ in 0..reps {
                bare_call(&plan, &mut bare_exec, &a_values, &b_values);
            }
            let b_ns = t.elapsed().as_nanos() as f64 / reps as f64;
            let t = Instant::now();
            for _ in 0..reps {
                ours_call(&op, &mut engine, &a, &b);
            }
            let a_ns = t.elapsed().as_nanos() as f64 / reps as f64;
            (a_ns, b_ns)
        };
        let t = Instant::now();
        for _ in 0..reps {
            bare_call(&plan, &mut bare_exec, &a_values, &b_values);
        }
        let aa1 = t.elapsed().as_nanos() as f64 / reps as f64;
        let t = Instant::now();
        for _ in 0..reps {
            bare_call(&plan, &mut bare_exec, &a_values, &b_values);
        }
        let aa2 = t.elapsed().as_nanos() as f64 / reps as f64;
        println!(
            "RAW length={n} block={block} order={} ours_ns={a_ns:.2} bare_ns={b_ns:.2} aa_a_ns={aa1:.2} aa_b_ns={aa2:.2}",
            if block % 2 == 0 { "AB" } else { "BA" }
        );
        ours.push(a_ns);
        bare.push(b_ns);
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
    for _ in 0..100 {
        ours_call(&op, &mut engine, &a, &b);
    }
    let ours_alloc = ALLOCS.load(Ordering::Relaxed) as f64 / 100.0;
    ALLOCS.store(0, Ordering::Relaxed);
    for _ in 0..100 {
        bare_call(&plan, &mut bare_exec, &a_values, &b_values);
    }
    let bare_alloc = ALLOCS.load(Ordering::Relaxed) as f64 / 100.0;
    let gate = match valid {
        false => "INVALID",
        true if diff_median <= 60.0 => "PASS",
        true => "FAIL",
    };
    println!(
        "SUMMARY length={n} reps={reps} blocks={blocks} ours_median_ns={ours_median:.2} bare_median_ns={bare_median:.2} diff_median_ns={diff_median:.2} aa_median_abs_ns={aa_median_abs:.2} aa_limit_ns={validity:.2} valid={valid} ours_alloc_per_call={ours_alloc:.2} bare_alloc_per_call={bare_alloc:.2} gate={gate}"
    );
}
