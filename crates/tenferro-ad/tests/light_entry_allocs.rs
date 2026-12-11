//! tenferro-rs#2874 stage 3: warm `exp`-chain counters and per-op allocation
//! verification for the pre-validated light engine entry.
//!
//! Runs in its own test binary so a counting `GlobalAlloc` does not perturb
//! other tests.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicU64, Ordering};

use tenferro_cpu::{cpu_capability_lookup_count, cpu_injectivity_validation_count, CpuEngine};
use tenferro_ops::dim_expr::DimExpr;
use tenferro_runtime::program::{CoreSemanticOp, ProgramInputSpec, SemanticProgramBuilder};
use tenferro_runtime::{
    light_fallback_count, light_kernel_count, run_direct_count, run_direct_fallback_count,
    runtime_run_count, CompiledGraph, DType, ExecutionEngine, GraphCompiler, Runtime, Tensor,
    TensorRead,
};

struct CountingAlloc;
static ALLOCS: AtomicU64 = AtomicU64::new(0);

// SAFETY: forwards every allocation call unchanged to `System`; only counts.
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        unsafe { System.alloc_zeroed(layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn exp_chain_graph(n: usize) -> CompiledGraph {
    let mut b = SemanticProgramBuilder::new();
    let x = b
        .input(ProgramInputSpec::new(
            DType::F32,
            [DimExpr::Const(2), DimExpr::Const(2)],
        ))
        .unwrap();
    let mut cur = x;
    for _ in 0..n {
        cur = b.add_op(CoreSemanticOp::Exp, &[cur]).unwrap()[0];
    }
    let frozen = b.finish(&[cur]).unwrap();
    GraphCompiler::new()
        .compile_frozen_program(&frozen)
        .unwrap()
}

fn measure_warm_exp_chain(n: usize) -> (u64, u64, u64, u64, u64, u64, u64) {
    let mut engine = CpuEngine::serial();
    let mut rb = Runtime::builder();
    rb.register_engine(tenferro_cpu::runtime_engine_registration(&engine).unwrap())
        .unwrap();
    let rt = rb.build().unwrap();
    let g = exp_chain_graph(n);
    let x = Tensor::from_vec_col_major(vec![2, 2], vec![0.01f32, 0.02, 0.03, 0.04]).unwrap();
    let reads = [TensorRead::from_tensor(&x)];
    let target = engine.target();
    let prepared = rt
        .prepare(&g, &reads, std::slice::from_ref(&target))
        .unwrap();

    // Warm-up: builds light program and populates buffer pool.
    for _ in 0..3 {
        let out = rt.run_direct(&mut engine, &prepared, &reads).unwrap();
        drop(out);
    }

    let r0 = runtime_run_count();
    let d0 = run_direct_count();
    let df0 = run_direct_fallback_count();
    let h0 = light_kernel_count();
    let lf0 = light_fallback_count();
    let cap0 = cpu_capability_lookup_count();
    let inj0 = cpu_injectivity_validation_count();
    let a0 = ALLOCS.load(Ordering::Relaxed);

    let out = rt.run_direct(&mut engine, &prepared, &reads).unwrap();
    let a1 = ALLOCS.load(Ordering::Relaxed);
    drop(out);

    assert_eq!(runtime_run_count() - r0, 0);
    assert_eq!(run_direct_count() - d0, 1);
    assert_eq!(run_direct_fallback_count() - df0, 0);
    (
        light_kernel_count() - h0,
        light_fallback_count() - lf0,
        cpu_capability_lookup_count() - cap0,
        cpu_injectivity_validation_count() - inj0,
        a1 - a0,
        runtime_run_count() - r0,
        run_direct_count() - d0,
    )
}

#[test]
fn warm_exp_chain_light_entry_has_zero_cap_zero_inj_and_zero_per_op_allocs() {
    let (h10, lf10, cap10, inj10, a10, r10, d10) = measure_warm_exp_chain(10);
    let (h20, lf20, cap20, inj20, a20, r20, d20) = measure_warm_exp_chain(20);

    assert_eq!((r10, r20), (0, 0), "Runtime::run calls must be 0");
    assert_eq!((d10, d20), (1, 1), "one direct run per chain");
    assert_eq!(h10, 10, "1 light kernel hit per op (N=10)");
    assert_eq!(h20, 20, "1 light kernel hit per op (N=20)");
    assert_eq!((lf10, lf20), (0, 0), "0 light fallbacks");
    assert_eq!((cap10, cap20), (0, 0), "0 capability lookups on warm run");
    assert_eq!(
        (inj10, inj20),
        (0, 0),
        "0 injectivity validation passes on warm run"
    );
    // The buffer pool recycles intermediate buffers, and `LightKernel` performs
    // zero heap allocations per instruction (slot-array allocation is O(1) per run).
    assert_eq!(
        a20, a10,
        "warm light exp chain must add 0 heap allocations per op (N=10: {a10}, N=20: {a20})"
    );
}
