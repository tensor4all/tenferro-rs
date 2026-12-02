//! `Runtime::run_cached` (#2796), the allocation-free signature comparison
//! (#2791) and the move-not-copy reshape of an owned last-use slot (#2790).
//!
//! The allocation tests run on a **fresh** engine so a pooled buffer cannot hide
//! a copy (see `binary_allocations.rs`), and count only the measuring thread.

use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicUsize, Ordering};

use tenferro_cpu::CpuEngine;
use tenferro_ops::dim_expr::DimExpr;
use tenferro_runtime::program::{CoreSemanticOp, ProgramInputSpec, SemanticProgramBuilder};
use tenferro_runtime::{
    CompiledGraph, DType, Determinism, ExecutionEngine, ExecutionPolicy, GraphCompiler,
    InputSignature, Output, Prepared, Runtime, Tensor, TensorRead,
};

const LEN: usize = 4096;
const PAYLOAD_BYTES: usize = LEN * size_of::<f64>();

thread_local! {
    static ENABLED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}
static TOTAL_ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);
static PAYLOAD_ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);

struct Allocator;

// SAFETY: every call is forwarded unchanged to System.
unsafe impl GlobalAlloc for Allocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if ENABLED.try_with(std::cell::Cell::get).unwrap_or(false) {
            TOTAL_ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
            if layout.size() >= PAYLOAD_BYTES {
                PAYLOAD_ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
            }
        }
        // SAFETY: the layout comes from the caller.
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: ptr and layout originate from System.
        unsafe { System.dealloc(ptr, layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        if ENABLED.try_with(std::cell::Cell::get).unwrap_or(false) {
            TOTAL_ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
            if size >= PAYLOAD_BYTES {
                PAYLOAD_ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
            }
        }
        // SAFETY: the original allocation and size are forwarded.
        unsafe { System.realloc(ptr, layout, size) }
    }
}

#[global_allocator]
static ALLOCATOR: Allocator = Allocator;

static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn serialize() -> std::sync::MutexGuard<'static, ()> {
    SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// `(total allocations, payload-sized allocations)` made by `f` on this thread.
fn counted<T>(f: impl FnOnce() -> T) -> (T, usize, usize) {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            ENABLED.with(|enabled| enabled.set(false));
        }
    }
    TOTAL_ALLOCATIONS.store(0, Ordering::Relaxed);
    PAYLOAD_ALLOCATIONS.store(0, Ordering::Relaxed);
    let _reset = Reset;
    ENABLED.with(|enabled| enabled.set(true));
    let value = f();
    ENABLED.with(|enabled| enabled.set(false));
    (
        value,
        TOTAL_ALLOCATIONS.load(Ordering::Relaxed),
        PAYLOAD_ALLOCATIONS.load(Ordering::Relaxed),
    )
}

fn new_runtime(engine: &CpuEngine) -> Runtime {
    let mut builder = Runtime::builder();
    builder
        .register_engine(tenferro_cpu::runtime_engine_registration(engine).unwrap())
        .unwrap();
    builder.build().unwrap()
}

fn input(b: &mut SemanticProgramBuilder, len: usize) -> tenferro_runtime::program::ProgramValue {
    b.input(ProgramInputSpec::new(DType::F64, vec![DimExpr::Const(len)]))
        .unwrap()
}

fn compile(
    b: SemanticProgramBuilder,
    outputs: &[tenferro_runtime::program::ProgramValue],
) -> CompiledGraph {
    GraphCompiler::new()
        .compile_frozen_program(&b.finish(outputs).unwrap())
        .unwrap()
}

fn data() -> Tensor {
    Tensor::from_vec_col_major(vec![LEN], (0..LEN).map(|i| (i as f64) * 1e-4).collect()).unwrap()
}

fn owned(output: &Output<'_>) -> Tensor {
    match output {
        Output::Owned(tensor) => Tensor::from_vec_col_major(
            tensor.shape().to_vec(),
            tensor.as_slice::<f64>().unwrap().to_vec(),
        )
        .unwrap(),
        Output::Borrowed(_) => panic!("expected an owned output"),
    }
}

fn ptr_of(output: &Output<'_>) -> *const f64 {
    match output {
        Output::Owned(tensor) => tensor.as_slice::<f64>().unwrap().as_ptr(),
        Output::Borrowed(_) => panic!("expected an owned output"),
    }
}

fn exp_prepared(engine: &CpuEngine, runtime: &Runtime, x: &Tensor) -> (CompiledGraph, Prepared) {
    let mut b = SemanticProgramBuilder::new();
    let v = input(&mut b, LEN);
    let e = b.add_op(CoreSemanticOp::Exp, &[v]).unwrap()[0];
    let graph = compile(b, &[e]);
    let target = engine.target();
    let prepared = runtime
        .prepare(
            &graph,
            &[TensorRead::from_tensor(x)],
            std::slice::from_ref(&target),
        )
        .unwrap();
    (graph, prepared)
}

#[test]
fn run_cached_returns_what_run_returns() {
    let _guard = serialize();
    let mut engine = CpuEngine::serial();
    let runtime = new_runtime(&engine);
    let x = data();
    let (_graph, prepared) = exp_prepared(&engine, &runtime, &x);
    let reads = [TensorRead::from_tensor(&x)];
    let via_run = runtime.run(&mut [&mut engine], &prepared, &reads).unwrap();
    let via_cached = runtime.run_cached(&mut engine, &prepared, &reads).unwrap();
    assert_eq!(
        owned(&via_run[0]).as_slice::<f64>().unwrap(),
        owned(&via_cached[0]).as_slice::<f64>().unwrap()
    );
}

#[test]
fn run_cached_for_another_runtime_returns_the_full_check_error() {
    let _guard = serialize();
    let mut engine = CpuEngine::serial();
    let runtime = new_runtime(&engine);
    let other = new_runtime(&engine);
    let x = data();
    let (_graph, prepared) = exp_prepared(&engine, &runtime, &x);
    let reads = [TensorRead::from_tensor(&x)];
    let expected = other
        .run(&mut [&mut engine], &prepared, &reads)
        .unwrap_err()
        .to_string();
    let actual = other
        .run_cached(&mut engine, &prepared, &reads)
        .unwrap_err()
        .to_string();
    assert_eq!(actual, expected);
    assert!(actual.contains("different runtime"), "{actual}");
}

#[test]
fn run_cached_with_a_stale_epoch_returns_the_full_check_error() {
    let _guard = serialize();
    let mut engine = CpuEngine::serial();
    let runtime = new_runtime(&engine);
    let x = data();
    let (_graph, prepared) = exp_prepared(&engine, &runtime, &x);
    let before = runtime.epoch().unwrap();
    runtime
        .reconfigure(|edit| {
            edit.execution_policy(ExecutionPolicy::new(Determinism::Fast, Some(1024), 7));
            Ok(())
        })
        .unwrap();
    assert_ne!(
        runtime.epoch().unwrap(),
        before,
        "reconfigure must advance the epoch"
    );
    let reads = [TensorRead::from_tensor(&x)];
    let expected = runtime
        .run(&mut [&mut engine], &prepared, &reads)
        .unwrap_err()
        .to_string();
    let actual = runtime
        .run_cached(&mut engine, &prepared, &reads)
        .unwrap_err()
        .to_string();
    assert_eq!(actual, expected);
    assert!(actual.contains("epoch"), "{actual}");
}

#[test]
fn run_cached_with_the_wrong_input_count_returns_the_full_check_error() {
    let _guard = serialize();
    let mut engine = CpuEngine::serial();
    let runtime = new_runtime(&engine);
    let x = data();
    let (_graph, prepared) = exp_prepared(&engine, &runtime, &x);
    let reads = [TensorRead::from_tensor(&x), TensorRead::from_tensor(&x)];
    let expected = runtime
        .run(&mut [&mut engine], &prepared, &reads)
        .unwrap_err()
        .to_string();
    let actual = runtime
        .run_cached(&mut engine, &prepared, &reads)
        .unwrap_err()
        .to_string();
    assert_eq!(actual, expected);
}

#[cfg(debug_assertions)]
#[test]
fn a_debug_build_rejects_a_mismatched_input_signature() {
    let _guard = serialize();
    let mut engine = CpuEngine::serial();
    let runtime = new_runtime(&engine);
    let x = data();
    let (_graph, prepared) = exp_prepared(&engine, &runtime, &x);
    let wrong = Tensor::from_vec_col_major(vec![LEN], vec![1.0_f32; LEN]).unwrap();
    let reads = [TensorRead::from_tensor(&wrong)];
    let expected = runtime
        .run(&mut [&mut engine], &prepared, &reads)
        .unwrap_err()
        .to_string();
    let actual = runtime
        .run_cached(&mut engine, &prepared, &reads)
        .unwrap_err()
        .to_string();
    assert_eq!(actual, expected);
}

/// #2791: `run` on a prepared program with matching inputs allocates no more
/// than `run_cached`, which checks nothing per call. Whatever is left is the
/// execution path's own cost, not a signature or metadata rebuild, and the only
/// payload-sized buffer is the output.
#[test]
fn run_matching_the_prepared_signature_allocates_no_more_than_run_cached() {
    let _guard = serialize();
    let mut engine = CpuEngine::serial();
    let runtime = new_runtime(&engine);
    let x = data();
    let (_graph, prepared) = exp_prepared(&engine, &runtime, &x);
    let reads = [TensorRead::from_tensor(&x)];
    // The engine settles its one-time lazy state on the first run, so measure
    // two runs that both find it settled.
    runtime.run(&mut [&mut engine], &prepared, &reads).unwrap();
    let (cached, cached_total, _) =
        counted(|| runtime.run_cached(&mut engine, &prepared, &reads).unwrap());
    black_box(cached);
    let (outputs, total, payload) =
        counted(|| runtime.run(&mut [&mut engine], &prepared, &reads).unwrap());
    black_box(owned(&outputs[0]));
    // The warmed engine takes the output buffer from its pool, so at most one
    // payload-sized allocation is left.
    assert!(payload <= 1, "{payload} payload-sized allocations");
    assert_eq!(
        total, cached_total,
        "run allocated {total} times against run_cached's {cached_total}"
    );
}

#[test]
fn matches_reads_allocates_nothing() {
    let _guard = serialize();
    let x = data();
    let reads = [TensorRead::from_tensor(&x)];
    let signature = InputSignature::from_reads(&reads).unwrap();
    let (matched, total, _) = counted(|| signature.matches_reads(&reads));
    assert!(matched);
    assert_eq!(total, 0, "matches_reads allocated");
    let other = Tensor::from_vec_col_major(vec![LEN + 1], vec![0.0_f64; LEN + 1]).unwrap();
    let (matched, total, _) =
        counted(|| signature.matches_reads(&[TensorRead::from_tensor(&other)]));
    assert!(!matched);
    assert_eq!(total, 0, "a mismatch allocated");
}

/// `y = reshape(exp(x))` with `y` a program output: the reshape is the `exp`
/// buffer relabelled, so the run makes one payload-sized buffer, not two.
#[test]
fn reshape_of_an_owned_last_use_slot_moves_the_buffer() {
    let _guard = serialize();
    let mut b = SemanticProgramBuilder::new();
    let v = input(&mut b, LEN);
    let e = b.add_op(CoreSemanticOp::Exp, &[v]).unwrap()[0];
    let y = b
        .add_op(
            CoreSemanticOp::Reshape {
                to_shape: vec![DimExpr::Const(64), DimExpr::Const(LEN / 64)],
            },
            &[e],
        )
        .unwrap()[0];
    let graph = compile(b, &[y]);
    let mut engine = CpuEngine::serial();
    let runtime = new_runtime(&engine);
    let x = data();
    let target = engine.target();
    let reads = [TensorRead::from_tensor(&x)];
    let prepared = runtime
        .prepare(&graph, &reads, std::slice::from_ref(&target))
        .unwrap();
    let (outputs, _, payload) =
        counted(|| runtime.run(&mut [&mut engine], &prepared, &reads).unwrap());
    assert_eq!(
        payload, 1,
        "exactly one payload-sized buffer (the exp output)"
    );
    let tensor = owned(&outputs[0]);
    assert_eq!(tensor.shape(), &[64, LEN / 64]);
    let expected: Vec<f64> = (0..LEN).map(|i| ((i as f64) * 1e-4).exp()).collect();
    for (got, want) in tensor.as_slice::<f64>().unwrap().iter().zip(&expected) {
        assert!((got - want).abs() <= 1e-12 * want.abs(), "{got} vs {want}");
    }
}

/// A reshape whose input is read again later still copies.
#[test]
fn reshape_of_a_slot_used_again_still_copies() {
    let _guard = serialize();
    let mut b = SemanticProgramBuilder::new();
    let v = input(&mut b, LEN);
    let e = b.add_op(CoreSemanticOp::Exp, &[v]).unwrap()[0];
    let y = b
        .add_op(
            CoreSemanticOp::Reshape {
                to_shape: vec![DimExpr::Const(64), DimExpr::Const(LEN / 64)],
            },
            &[e],
        )
        .unwrap()[0];
    let t = b.add_op(CoreSemanticOp::Tanh, &[e]).unwrap()[0];
    let graph = compile(b, &[y, t, e]);
    let mut engine = CpuEngine::serial();
    let runtime = new_runtime(&engine);
    let x = data();
    let target = engine.target();
    let reads = [TensorRead::from_tensor(&x)];
    let prepared = runtime
        .prepare(&graph, &reads, std::slice::from_ref(&target))
        .unwrap();
    let outputs = runtime.run(&mut [&mut engine], &prepared, &reads).unwrap();
    assert_ne!(
        ptr_of(&outputs[0]),
        ptr_of(&outputs[2]),
        "outputs must not alias"
    );
    assert_eq!(
        owned(&outputs[0]).as_slice::<f64>().unwrap(),
        owned(&outputs[2]).as_slice::<f64>().unwrap()
    );
}

/// A cache hit in `run` builds no `InputSignature` (#2791): its allocations are
/// the engine's own, so a run on a warm engine allocates the same on every call,
/// and the signature comparison alone allocates nothing.
#[test]
fn run_hit_allocations_are_stable_and_signature_free() {
    let _guard = serialize();
    let mut engine = CpuEngine::serial();
    let runtime = new_runtime(&engine);
    let x = data();
    let (_graph, prepared) = exp_prepared(&engine, &runtime, &x);
    let reads = [TensorRead::from_tensor(&x)];
    let _ = runtime.run(&mut [&mut engine], &prepared, &reads).unwrap();
    let (_, first, _) = counted(|| runtime.run(&mut [&mut engine], &prepared, &reads).unwrap());
    let (_, second, _) = counted(|| runtime.run(&mut [&mut engine], &prepared, &reads).unwrap());
    eprintln!("run hit allocations: {first}, {second}");
    assert_eq!(first, second);
    let signature = InputSignature::from_reads(&reads).unwrap();
    let (_, signature_allocations, _) = counted(|| signature.matches_reads(&reads));
    assert_eq!(signature_allocations, 0);
}
