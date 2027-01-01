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
//! - Additional rows (reported only) cover `MatMul` (400x12)(12x4) in `f64`
//!   and `c64` with 1, 8 and 64 shapes in turn, and `DotGeneral` `A^H B` with
//!   a conjugated `A` at A 400x12, B 400x4 and A 400x60, B 400x60 (`c64`),
//!   each at 1, 2 and 4 threads. Their bare arm is colmat directly
//!   (`matmul_with_conj_uninit`), with `Conj::Yes` on `A` for `A^H B`.

use cpueinsum::tcontract::api::{
    DType as ContractDType, DotGeneral as ContractDotGeneral, LayoutSpec, OperandSpec, Problem,
};
use cpueinsum::tcontract::{FaerLimit, PlanConfig, SliceAccumulationSource};
use cpueinsum::{BinaryPlan, Exec as ContractExec};
use num_complex::Complex64;
use std::{
    alloc::{GlobalAlloc, Layout as AllocLayout, System},
    hint::black_box,
    mem::MaybeUninit,
    sync::atomic::{AtomicUsize, Ordering},
    time::{Duration, Instant},
};
use tenferro_core::{
    op::{apply, Input},
    tensor::Tensor,
};
use tenferro_cpu::faer::{
    linalg::matmul::matmul_with_conj_uninit, Conj, MatRef, MatUninitMut, Par,
};
use tenferro_cpu::one_route::{engine, serial, CpuEngineExt};
use tenferro_cpu::threadteam;
use tenferro_route_ops::{DotGeneral, MatMul};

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

/// Keeps a reserved member awake across the calls of one timed block, but lets
/// it park before the other arm's block on the same cores: the default 300_000
/// polls outlasts a whole block and leaves the idle arm spinning on the active
/// arm's CPUs.
const SPIN_POLLS: u32 = 1024;

fn route_engine(threads: usize) -> tenferro_core::engine::Engine {
    let engine = if threads == 1 {
        serial()
    } else {
        let pool = threadteam::Pool::builder()
            .threads(threads)
            .thread_name(move |i| format!("gate-route-{threads}-{i}"))
            .acquire_timeout(Duration::from_secs(10))
            .spin_polls(SPIN_POLLS)
            .build()
            .expect("pool");
        engine(pool)
    };
    assert_eq!(
        engine.threads(),
        threads,
        "route engine fell back from {threads} threads"
    );
    engine
}

fn colmat_team(threads: usize) -> Option<threadteam::Team> {
    if threads == 1 {
        None
    } else {
        let pool = threadteam::Pool::builder()
            .threads(threads)
            .thread_name(move |i| format!("gate-bare-{threads}-{i}"))
            .acquire_timeout(Duration::from_secs(10))
            .spin_polls(SPIN_POLLS)
            .build()
            .expect("pool");
        Some(pool.into_team(threads).expect("team"))
    }
}

fn time_cycle(reps: usize, shapes: usize, f: &mut dyn FnMut(usize)) -> f64 {
    let start = Instant::now();
    for i in 0..reps {
        f(i % shapes);
    }
    start.elapsed().as_nanos() as f64 / reps as f64
}

#[derive(Clone, Copy)]
enum BaselineMode {
    Seq,
    TeamKept,
    TokenPerCall,
}

impl BaselineMode {
    fn label(self) -> &'static str {
        match self {
            BaselineMode::Seq => "seq",
            BaselineMode::TeamKept => "team-kept",
            BaselineMode::TokenPerCall => "token-per-call",
        }
    }
}

trait BareArm {
    fn call(&mut self, idx: usize);
    fn cycle(&mut self, reps: usize, shapes: usize) -> f64;
}

struct BareRunner<'a, F> {
    mode: BaselineMode,
    team: &'a mut Option<threadteam::Team>,
    threads: usize,
    call: F,
}

impl<F> BareRunner<'_, F>
where
    F: FnMut(usize, Par<'_>),
{
    fn call_one(&mut self, idx: usize) {
        match self.mode {
            BaselineMode::Seq => (self.call)(idx, Par::Seq),
            BaselineMode::TeamKept | BaselineMode::TokenPerCall => {
                let threads = self.threads;
                let call = &mut self.call;
                let team = self.team.as_mut().expect("colmat team");
                let mut token = team.exec_mut(threads);
                token
                    .team(|team| call(idx, Par::Team(team)))
                    .expect("team scope");
            }
        }
    }

    fn run_cycle(&mut self, reps: usize, shapes: usize) -> f64 {
        match self.mode {
            BaselineMode::Seq => {
                let call = &mut self.call;
                let start = Instant::now();
                for i in 0..reps {
                    call(i % shapes, Par::Seq);
                }
                start.elapsed().as_nanos() as f64 / reps as f64
            }
            BaselineMode::TeamKept => {
                let threads = self.threads;
                let call = &mut self.call;
                let team = self.team.as_mut().expect("colmat team");
                let mut token = team.exec_mut(threads);
                token
                    .team(|mut team| {
                        let start = Instant::now();
                        for i in 0..reps {
                            call(i % shapes, Par::Team(team.reborrow()));
                        }
                        start.elapsed().as_nanos() as f64 / reps as f64
                    })
                    .expect("team scope")
            }
            BaselineMode::TokenPerCall => {
                let threads = self.threads;
                let call = &mut self.call;
                let team = self.team.as_mut().expect("colmat team");
                let start = Instant::now();
                for i in 0..reps {
                    let mut token = team.exec_mut(threads);
                    token
                        .team(|team| call(i % shapes, Par::Team(team)))
                        .expect("team scope");
                }
                start.elapsed().as_nanos() as f64 / reps as f64
            }
        }
    }
}

impl<F> BareArm for BareRunner<'_, F>
where
    F: FnMut(usize, Par<'_>),
{
    fn call(&mut self, idx: usize) {
        self.call_one(idx);
    }

    fn cycle(&mut self, reps: usize, shapes: usize) -> f64 {
        self.run_cycle(reps, shapes)
    }
}

fn measure_dense(
    name: &str,
    limit: Option<f64>,
    base_reps: usize,
    shapes: usize,
    ours: &mut dyn FnMut(usize),
    bare: &mut dyn BareArm,
) -> String {
    let reps = if shapes == 1 {
        base_reps
    } else {
        shapes * ((base_reps / shapes).max(2))
    };
    for i in 0..(shapes * 2).max(20) {
        ours(i % shapes);
        bare.call(i % shapes);
    }
    let blocks = 30usize;
    let (mut ours_v, mut bare_v, mut aa_a, mut aa_b) = (
        Vec::with_capacity(blocks),
        Vec::with_capacity(blocks),
        Vec::with_capacity(blocks),
        Vec::with_capacity(blocks),
    );
    for block in 0..blocks {
        let (a, b) = if block % 2 == 0 {
            let a = time_cycle(reps, shapes, ours);
            (a, bare.cycle(reps, shapes))
        } else {
            let b = bare.cycle(reps, shapes);
            (time_cycle(reps, shapes, ours), b)
        };
        let c = bare.cycle(reps, shapes);
        let d = bare.cycle(reps, shapes);
        println!(
            "RAW {name} block={block} ours_ns={a:.2} bare_ns={b:.2} control_a_ns={c:.2} control_b_ns={d:.2}"
        );
        ours_v.push(a);
        bare_v.push(b);
        aa_a.push(c);
        aa_b.push(d);
    }
    let mut diffs: Vec<f64> = ours_v.iter().zip(&bare_v).map(|(a, b)| a - b).collect();
    let diff_median = median(&mut diffs);
    let mut aa_diffs: Vec<f64> = aa_a.iter().zip(&aa_b).map(|(a, b)| (a - b).abs()).collect();
    let aa_median_abs = median(&mut aa_diffs);
    let mut bare_copy = bare_v.clone();
    let bare_median = median(&mut bare_copy);
    let mut ours_copy = ours_v.clone();
    let ours_median = median(&mut ours_copy);
    let validity = (bare_median * 0.10).max(5.0);
    let valid = aa_median_abs <= validity;

    let samples = 20usize;
    ALLOCS.store(0, Ordering::Relaxed);
    for i in 0..samples {
        ours(i % shapes);
    }
    let ours_alloc = ALLOCS.load(Ordering::Relaxed) as f64 / samples as f64;
    ALLOCS.store(0, Ordering::Relaxed);
    for i in 0..samples {
        bare.call(i % shapes);
    }
    let bare_alloc = ALLOCS.load(Ordering::Relaxed) as f64 / samples as f64;
    let gate = match limit {
        None => "REPORT",
        Some(_) if !valid => "INVALID",
        Some(limit) if diff_median <= limit => "PASS",
        Some(_) => "FAIL",
    };
    format!(
        "SUMMARY {name} reps={reps} blocks={blocks} ours_median_ns={ours_median:.2} bare_median_ns={bare_median:.2} diff_median_ns={diff_median:.2} aa_median_abs_ns={aa_median_abs:.2} aa_limit_ns={validity:.2} valid={valid} ours_alloc_per_call={ours_alloc:.2} bare_alloc_per_call={bare_alloc:.2} gate={gate}"
    )
}

macro_rules! bare_gemm {
    ($ty:ty, $one:expr, $conj:expr, $dst_m:expr, $dst_n:expr, $lhs:expr, $rhs:expr, $par:expr) => {{
        let mut out = vec![MaybeUninit::<$ty>::uninit(); $dst_m * $dst_n];
        let dst = MatUninitMut::from_column_major_slice_mut(&mut out, $dst_m, $dst_n);
        let lhs = $lhs;
        let rhs = $rhs;
        let _ = matmul_with_conj_uninit(dst, lhs, $conj, rhs, Conj::No, $one, $par);
        black_box(out);
    }};
}

fn make_f64(rows: usize, cols: usize, salt: f64) -> (Vec<f64>, Tensor) {
    let values: Vec<f64> = (0..rows * cols)
        .map(|i| ((i * 7 + 3) % 13) as f64 * 0.25 + salt)
        .collect();
    let tensor: Tensor = Tensor::new([rows, cols], &values).unwrap().cast().unwrap();
    (values, tensor)
}

fn make_c64(rows: usize, cols: usize, salt: f64) -> (Vec<Complex64>, Tensor) {
    let values: Vec<Complex64> = (0..rows * cols)
        .map(|i| {
            Complex64::new(
                ((i * 7 + 3) % 13) as f64 * 0.25 + salt,
                ((i * 5 + 1) % 11) as f64 * 0.125 - 0.25,
            )
        })
        .collect();
    let tensor: Tensor = Tensor::new([rows, cols], &values).unwrap().cast().unwrap();
    (values, tensor)
}

macro_rules! run_matmul_rows {
    ($rows:ident, $ty:ty, $dtype:expr, $one:expr, $make:ident, $threads:expr, $mode:expr, $engine:ident, $team:ident) => {{
        let op = MatMul;
        let mode = $mode;
        let threads = $threads;
        for shape_count in [1usize, 8, 64] {
            let shapes: Vec<(Vec<$ty>, Tensor, Vec<$ty>, Tensor)> = (0..shape_count)
                .map(|s| {
                    let m = 400 + s;
                    let (av, a) = $make(m, 12, 0.5 + 0.01 * s as f64);
                    let (bv, b) = $make(12, 4, 0.75 + 0.01 * s as f64);
                    (av, a, bv, b)
                })
                .collect();
            $engine.clear_caches();
            let mut ours = |idx: usize| {
                let (_, a, _, b) = &shapes[idx];
                let out = apply(
                    &op,
                    &mut $engine,
                    [Input::from(black_box(a)), Input::from(black_box(b))],
                )
                .unwrap();
                black_box(out);
            };
            let call = |idx: usize, par: Par<'_>| {
                let (av, _, bv, _) = &shapes[idx];
                let m = 400 + idx;
                let lhs = MatRef::from_column_major_slice(black_box(av), m, 12);
                let rhs = MatRef::from_column_major_slice(black_box(bv), 12, 4);
                bare_gemm!($ty, $one, Conj::No, m, 4, lhs, rhs, par);
            };
            let mut bare = BareRunner {
                mode,
                team: &mut $team,
                threads,
                call,
            };
            $rows.push(measure_dense(
                &format!(
                    "matmul m=400 k=12 n=4 dtype={} shapes={} threads={} baseline={}",
                    $dtype,
                    shape_count,
                    threads,
                    mode.label()
                ),
                None,
                100,
                shape_count,
                &mut ours,
                &mut bare,
            ));
        }
    }};
}

macro_rules! run_dot_rows {
    ($rows:ident, $ty:ty, $dtype:expr, $one:expr, $make:ident, $threads:expr, $mode:expr, $engine:ident, $team:ident) => {{
        let op = DotGeneral::new(&[0], &[0], &[], &[]);
        let mode = $mode;
        let threads = $threads;
        for (m, k, n) in [(400usize, 12usize, 4usize), (400, 60, 60)] {
            let (av, a) = $make(m, k, 0.5);
            let (bv, b) = $make(m, n, 0.75);
            $engine.clear_caches();
            let mut ours = |_idx: usize| {
                let out = apply(
                    &op,
                    &mut $engine,
                    [
                        Input::from(black_box(&a)).conj(),
                        Input::from(black_box(&b)),
                    ],
                )
                .unwrap();
                black_box(out);
            };
            let call = |_idx: usize, par: Par<'_>| {
                let lhs = MatRef::from_column_major_slice(black_box(&av), m, k).transpose();
                let rhs = MatRef::from_column_major_slice(black_box(&bv), m, n);
                bare_gemm!($ty, $one, Conj::Yes, k, n, lhs, rhs, par);
            };
            let mut bare = BareRunner {
                mode,
                team: &mut $team,
                threads,
                call,
            };
            $rows.push(measure_dense(
                &format!(
                    "dot_general A^H B A={}x{} B={}x{} dtype={} threads={} baseline={}",
                    m,
                    k,
                    m,
                    n,
                    $dtype,
                    threads,
                    mode.label()
                ),
                None,
                100,
                1,
                &mut ours,
                &mut bare,
            ));
        }
    }};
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
    let mut rows = Vec::new();
    for threads in [1usize, 2, 4] {
        let mut engine = route_engine(threads);
        let mut team = colmat_team(threads);
        let modes: &[BaselineMode] = if threads == 1 {
            &[BaselineMode::Seq]
        } else {
            &[BaselineMode::TeamKept, BaselineMode::TokenPerCall]
        };
        for &mode in modes {
            run_matmul_rows!(rows, f64, "f64", 1.0_f64, make_f64, threads, mode, engine, team);
            run_matmul_rows!(
                rows,
                Complex64,
                "c64",
                Complex64::new(1.0, 0.0),
                make_c64,
                threads,
                mode,
                engine,
                team
            );
            run_dot_rows!(
                rows,
                Complex64,
                "c64",
                Complex64::new(1.0, 0.0),
                make_c64,
                threads,
                mode,
                engine,
                team
            );
        }
    }
    println!("DECISION");
    for row in rows {
        println!("{row}");
    }
}
