//! CPU overhead gate harness for the stage 2 `MatMul` contraction.
//!
//! Predeclared rules (section 14 of #3453):
//! - One process, one thread, release build, baseline target features, no
//!   `target-cpu` override. The harness process is pinned by the caller.
//! - Reports `MatMul` at square sizes n = 2, 4, 8, 16 and alternating two
//!   shapes (`2x2 * 2x2` alternating with `3x2 * 2x2`), each against BOTH bare
//!   calls:
//!   1. `plan`: a precompiled `cpueinsum::BinaryPlan<f64>` executing into a
//!      fresh `Vec<MaybeUninit<f64>>` via `execute_uninit_slices`.
//!   2. `one_item`: a bare serial one-item GEMM into a fresh
//!      `Vec<MaybeUninit<f64>>` (fixed-size `SmallGemm` kernel for `2x2` and
//!      `4x4`, `faer::linalg::matmul::matmul_with_conj_uninit` with `Par::Seq`
//!      for `8x8`, `16x16`, and `3x2 * 2x2`).
//! - Plans are precompiled once per shape outside the timed loops.
//! - 30 balanced blocks per row; order alternates inside each block. Each
//!   sample is the mean per call of one block. The reported difference is the
//!   median of the 30 paired per-call differences.
//! - A/A control is two identical bare arms. A run is valid when the median
//!   absolute A/A paired difference is at most `max(5 ns, 10% of the bare
//!   median)`; otherwise the gate reports INVALID, never PASS.
//! - Both arms take their inputs through `black_box`.
//! - Gate at n = 2 (`2x2`, `bare=plan`): median(ours - bare) <= 60 ns.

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
use tenferro_cpu::faer::{
    linalg::matmul::matmul_with_conj_uninit, Conj, MatRef, MatUninitMut, Par,
};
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

fn bare_plan(m: usize, k: usize, n: usize) -> BinaryPlan<f64> {
    let spec = |rows: usize, cols: usize| {
        OperandSpec::new(
            LayoutSpec::new(&[rows, cols], &[1, rows as isize], 0).expect("valid matrix layout"),
        )
    };
    let problem = Problem::from_dot_general(
        ContractDType::F64,
        spec(m, k),
        spec(k, n),
        spec(m, n),
        &ContractDotGeneral::new(&[1], &[0], &[], &[]),
    )
    .expect("valid matmul problem");
    let config = PlanConfig {
        faer_limit: FaerLimit::NONE,
        ..PlanConfig::default()
    };
    BinaryPlan::<f64>::new(&problem, &config).expect("valid matmul plan")
}

fn bare_plan_call(
    plan: &BinaryPlan<f64>,
    exec: &mut ContractExec<'_>,
    a: &[f64],
    b: &[f64],
    out_len: usize,
) -> Vec<MaybeUninit<f64>> {
    let mut out = vec![MaybeUninit::<f64>::uninit(); out_len];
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
    out
}

/// Fixed-size compact column-major `N x N` GEMM matching `tcontract`'s
/// `SmallGemm::Kernel` IEEE operation order (no FMA, writing into
/// `MaybeUninit<f64>`).
#[inline]
fn small_gemm_uninit<const N: usize>(a: &[f64], b: &[f64], dst: &mut [MaybeUninit<f64>]) {
    let nn = N * N;
    let a = &a[..nn];
    let b = &b[..nn];
    let dst = &mut dst[..nn];
    let mut am = [[0.0_f64; N]; N];
    let mut bm = [[0.0_f64; N]; N];
    for j in 0..N {
        for i in 0..N {
            am[j][i] = a[i + j * N];
            bm[j][i] = b[i + j * N];
        }
    }
    for j in 0..N {
        for i in 0..N {
            let mut s = am[0][i] * bm[j][0];
            for k in 1..N {
                s += am[k][i] * bm[j][k];
            }
            dst[i + j * N].write(s);
        }
    }
}

#[derive(Clone, Copy)]
enum OneItemKernel {
    Small2,
    Small4,
    Faer { m: usize, k: usize, n: usize },
}

impl OneItemKernel {
    fn for_shape(m: usize, k: usize, n: usize) -> Self {
        match (m, k, n) {
            (2, 2, 2) => Self::Small2,
            (4, 4, 4) => Self::Small4,
            _ => Self::Faer { m, k, n },
        }
    }

    #[inline]
    fn call(self, a: &[f64], b: &[f64]) -> Vec<MaybeUninit<f64>> {
        let a = black_box(a);
        let b = black_box(b);
        match self {
            Self::Small2 => {
                let mut out = vec![MaybeUninit::<f64>::uninit(); 4];
                small_gemm_uninit::<2>(a, b, &mut out);
                out
            }
            Self::Small4 => {
                let mut out = vec![MaybeUninit::<f64>::uninit(); 16];
                small_gemm_uninit::<4>(a, b, &mut out);
                out
            }
            Self::Faer { m, k, n } => {
                let mut out = vec![MaybeUninit::<f64>::uninit(); m * n];
                let dst = MatUninitMut::from_column_major_slice_mut(&mut out, m, n);
                let lhs = MatRef::from_column_major_slice(a, m, k);
                let rhs = MatRef::from_column_major_slice(b, k, n);
                let _ = matmul_with_conj_uninit(dst, lhs, Conj::No, rhs, Conj::No, 1.0, Par::Seq);
                out
            }
        }
    }
}

fn ours_call(op: &MatMul, engine: &mut tenferro_core::engine::Engine, a: &Tensor, b: &Tensor) {
    let out = apply(op, engine, [black_box(a), black_box(b)]).expect("route contraction");
    black_box(out);
}

fn median(values: &mut [f64]) -> f64 {
    values.sort_by(|a, b| a.partial_cmp(b).unwrap());
    values[values.len() / 2]
}

fn make_matrix(rows: usize, cols: usize, salt: f64) -> (Vec<f64>, Tensor) {
    let values: Vec<f64> = (0..rows * cols)
        .map(|i| ((i * 7 + 3) % 13) as f64 * 0.25 + salt)
        .collect();
    let tensor: Tensor = Tensor::new([rows, cols], &values)
        .expect("input tensor")
        .cast()
        .expect("dynamic tensor");
    (values, tensor)
}

fn verify_bit_parity(
    op: &MatMul,
    plan: &BinaryPlan<f64>,
    kernel: OneItemKernel,
    a: (&[f64], &Tensor),
    b: (&[f64], &Tensor),
    out_len: usize,
) {
    let mut engine = serial();
    let mut exec = ContractExec::serial();
    let route_out = apply(op, &mut engine, [a.1, b.1]).expect("route parity");
    let route_guard = route_out.map().expect("route map");
    let route_data = route_guard.host::<f64>().expect("route f64").data();

    let plan_out = bare_plan_call(plan, &mut exec, a.0, b.0, out_len);
    let one_out = kernel.call(a.0, b.0);
    for i in 0..out_len {
        // SAFETY: both bare calls initialize every slot of the output.
        let p = unsafe { plan_out[i].assume_init() };
        let o = unsafe { one_out[i].assume_init() };
        assert_eq!(
            route_data[i].to_bits(),
            p.to_bits(),
            "route vs plan mismatch at {i}"
        );
        assert_eq!(p.to_bits(), o.to_bits(), "plan vs one_item mismatch at {i}");
    }
}

#[allow(clippy::too_many_arguments)]
fn measure_row(
    shape: &str,
    bare_kind: &str,
    reps: usize,
    calls_per_rep: usize,
    blocks: usize,
    gate_limit_ns: Option<f64>,
    mut run_ours: impl FnMut(),
    mut run_bare: impl FnMut(),
) -> String {
    for _ in 0..200 {
        run_ours();
        run_bare();
    }
    let denom = (reps * calls_per_rep) as f64;
    let mut ours = Vec::with_capacity(blocks);
    let mut bare = Vec::with_capacity(blocks);
    let mut aa_a = Vec::with_capacity(blocks);
    let mut aa_b = Vec::with_capacity(blocks);
    println!("RAW shape={shape} bare={bare_kind} block arm ours_ns bare_ns aa_a_ns aa_b_ns");
    for block in 0..blocks {
        let (a_ns, b_ns) = if block % 2 == 0 {
            let t = Instant::now();
            for _ in 0..reps {
                run_ours();
            }
            let a_ns = t.elapsed().as_nanos() as f64 / denom;
            let t = Instant::now();
            for _ in 0..reps {
                run_bare();
            }
            let b_ns = t.elapsed().as_nanos() as f64 / denom;
            (a_ns, b_ns)
        } else {
            let t = Instant::now();
            for _ in 0..reps {
                run_bare();
            }
            let b_ns = t.elapsed().as_nanos() as f64 / denom;
            let t = Instant::now();
            for _ in 0..reps {
                run_ours();
            }
            let a_ns = t.elapsed().as_nanos() as f64 / denom;
            (a_ns, b_ns)
        };
        let t = Instant::now();
        for _ in 0..reps {
            run_bare();
        }
        let aa1 = t.elapsed().as_nanos() as f64 / denom;
        let t = Instant::now();
        for _ in 0..reps {
            run_bare();
        }
        let aa2 = t.elapsed().as_nanos() as f64 / denom;
        println!(
            "RAW shape={shape} bare={bare_kind} block={block} order={} ours_ns={a_ns:.2} bare_ns={b_ns:.2} aa_a_ns={aa1:.2} aa_b_ns={aa2:.2}",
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

    let alloc_reps = 100usize;
    let alloc_denom = (alloc_reps * calls_per_rep) as f64;
    ALLOCS.store(0, Ordering::Relaxed);
    for _ in 0..alloc_reps {
        run_ours();
    }
    let ours_alloc = ALLOCS.load(Ordering::Relaxed) as f64 / alloc_denom;
    ALLOCS.store(0, Ordering::Relaxed);
    for _ in 0..alloc_reps {
        run_bare();
    }
    let bare_alloc = ALLOCS.load(Ordering::Relaxed) as f64 / alloc_denom;

    let gate = match (gate_limit_ns, valid) {
        (_, false) => "INVALID",
        (Some(limit), true) if diff_median <= limit => "PASS",
        (Some(_), true) => "FAIL",
        (None, true) => "REPORT",
    };
    let line = format!(
        "SUMMARY shape={shape} bare={bare_kind} reps={reps} blocks={blocks} ours_median_ns={ours_median:.2} bare_median_ns={bare_median:.2} diff_median_ns={diff_median:.2} aa_median_abs_ns={aa_median_abs:.2} aa_limit_ns={validity:.2} valid={valid} ours_alloc_per_call={ours_alloc:.2} bare_alloc_per_call={bare_alloc:.2} gate={gate}"
    );
    println!("{line}");
    line
}

fn main() {
    let blocks = 30usize;
    let op = MatMul;
    let mut decision = Vec::new();

    for (n, reps) in [(2usize, 2000usize), (4, 1000), (8, 500), (16, 200)] {
        let shape = format!("{n}x{n}");
        let (a_values, a) = make_matrix(n, n, 0.5);
        let (b_values, b) = make_matrix(n, n, -0.25);
        let plan = bare_plan(n, n, n);
        let kernel = OneItemKernel::for_shape(n, n, n);
        let out_len = n * n;
        verify_bit_parity(
            &op,
            &plan,
            kernel,
            (&a_values, &a),
            (&b_values, &b),
            out_len,
        );

        let mut bare_exec = ContractExec::serial();
        let mut engine = serial();
        let gate_limit = if n == 2 { Some(60.0) } else { None };
        decision.push(measure_row(
            &shape,
            "plan",
            reps,
            1,
            blocks,
            gate_limit,
            || ours_call(&op, &mut engine, &a, &b),
            || {
                black_box(bare_plan_call(
                    &plan,
                    &mut bare_exec,
                    &a_values,
                    &b_values,
                    out_len,
                ));
            },
        ));

        let mut engine = serial();
        decision.push(measure_row(
            &shape,
            "one_item",
            reps,
            1,
            blocks,
            None,
            || ours_call(&op, &mut engine, &a, &b),
            || {
                black_box(kernel.call(&a_values, &b_values));
            },
        ));
    }

    // Alternating two shapes: 2x2 * 2x2 and 3x2 * 2x2 (two distinct plan keys
    // alternating every call so the single-entry recent cache misses each time).
    let (a1_vals, a1) = make_matrix(2, 2, 0.5);
    let (b1_vals, b1) = make_matrix(2, 2, -0.25);
    let (a2_vals, a2) = make_matrix(3, 2, 0.75);
    let (b2_vals, b2) = make_matrix(2, 2, 0.125);
    let plan1 = bare_plan(2, 2, 2);
    let plan2 = bare_plan(3, 2, 2);
    let kernel1 = OneItemKernel::for_shape(2, 2, 2);
    let kernel2 = OneItemKernel::for_shape(3, 2, 2);
    verify_bit_parity(&op, &plan1, kernel1, (&a1_vals, &a1), (&b1_vals, &b1), 4);
    verify_bit_parity(&op, &plan2, kernel2, (&a2_vals, &a2), (&b2_vals, &b2), 6);

    let alt_reps = 1000usize;
    let mut bare_exec = ContractExec::serial();
    let mut engine = serial();
    decision.push(measure_row(
        "alt_2x2_3x2",
        "plan",
        alt_reps,
        2,
        blocks,
        None,
        || {
            ours_call(&op, &mut engine, &a1, &b1);
            ours_call(&op, &mut engine, &a2, &b2);
        },
        || {
            black_box(bare_plan_call(
                &plan1,
                &mut bare_exec,
                &a1_vals,
                &b1_vals,
                4,
            ));
            black_box(bare_plan_call(
                &plan2,
                &mut bare_exec,
                &a2_vals,
                &b2_vals,
                6,
            ));
        },
    ));

    let mut engine = serial();
    decision.push(measure_row(
        "alt_2x2_3x2",
        "one_item",
        alt_reps,
        2,
        blocks,
        None,
        || {
            ours_call(&op, &mut engine, &a1, &b1);
            ours_call(&op, &mut engine, &a2, &b2);
        },
        || {
            black_box(kernel1.call(&a1_vals, &b1_vals));
            black_box(kernel2.call(&a2_vals, &b2_vals));
        },
    ));

    println!("DECISION");
    for line in decision {
        println!("{line}");
    }
}
