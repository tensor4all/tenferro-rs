//! Preparation must be linear in operations plus program inputs (#3312).
//!
//! The specialization projection holds one entry per program input. A copy of it
//! (or of the per-input requirements) per operation makes the cost of one more
//! operation grow with the input count. These tests measure that cross term in
//! allocated bytes and verify exact single-projection accounting in
//! [`tenferro_runtime::Prepared::retained_bytes`].
//!
//! Every operation reads one input and writes one output, so shape metadata does
//! not grow with the input count and cannot hide or imitate the cross term.
//!
//! Note on reproducing the pre-fix regression on `main`:
//! `preparation_allocations_per_operation_do_not_depend_on_the_input_count` uses
//! only pre-existing `Runtime::prepare`/`Runtime::run` APIs (not
//! `Prepared::retained_bytes`), and fails when copied standalone onto `main`
//! where `tenferro-cpu/src/runtime_adapter.rs` cloned the projection into every
//! `PreparedOperation` and `tenferro-runtime/src/runtime/machinery/preparation.rs`
//! validated each operation's copy. `retained_bytes_count_the_projection_once`
//! exercises the new `Prepared::retained_bytes` API added in this change.
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::mem::size_of;

use tenferro_cpu::CpuEngine;
use tenferro_runtime::{
    DType, ExecutionEngine, GraphCompiler, Prepared, Runtime, Tensor, TraceContext,
};
use tenferro_tensor::TensorRead;

// Only the preparing thread is counted.
thread_local! {
    static COUNTING: Cell<bool> = const { Cell::new(false) };
    static BYTES: Cell<usize> = const { Cell::new(0) };
}

fn record(size: usize) {
    if COUNTING.try_with(Cell::get).unwrap_or(false) {
        let _ = BYTES.try_with(|bytes| bytes.set(bytes.get() + size));
    }
}

struct Allocator;

// SAFETY: all allocations and deallocations are forwarded unchanged to System.
unsafe impl GlobalAlloc for Allocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record(layout.size());
        // SAFETY: the original allocation layout is passed to System.
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: ptr and layout originate from System.
        unsafe { System.dealloc(ptr, layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        record(size);
        // SAFETY: the original allocation and requested size are forwarded.
        unsafe { System.realloc(ptr, layout, size) }
    }
}

#[global_allocator]
static ALLOCATOR: Allocator = Allocator;

/// Prepare `op_count` operations over `input_count` inputs of shape `[4]`.
///
/// The operations cycle through the elementwise, reduction and indexing
/// families, so preparation also walks the specialization redirect that the
/// indexing family asks for.
fn prepare_mixed(op_count: usize, input_count: usize) -> (usize, Prepared) {
    let trace = TraceContext::new();
    let inputs = (0..input_count)
        .map(|_| trace.input_concrete_shape(DType::F64, &[4]).unwrap())
        .collect::<Vec<_>>();
    let outputs = (0..op_count)
        .map(|k| {
            let input = &inputs[k % input_count];
            match k % 3 {
                0 => input.neg(),
                1 => input.reduce_sum(Some(&[0])),
                _ => input.reverse(&[0]),
            }
            .unwrap()
        })
        .collect::<Vec<_>>();
    let program = GraphCompiler::new()
        .compile(
            &outputs.iter().collect::<Vec<_>>(),
            &inputs.iter().collect::<Vec<_>>(),
        )
        .unwrap();
    let data = (0..input_count)
        .map(|_| Tensor::from_vec_col_major(vec![4], vec![1.0_f64, 2.0, 3.0, 4.0]).unwrap())
        .collect::<Vec<_>>();
    let reads = data.iter().map(TensorRead::from_tensor).collect::<Vec<_>>();
    let mut engine = CpuEngine::serial();
    let mut builder = Runtime::builder();
    builder
        .register_engine(tenferro_cpu::runtime_engine_registration(&engine).unwrap())
        .unwrap();
    let runtime = builder.build().unwrap();

    BYTES.with(|bytes| bytes.set(0));
    COUNTING.with(|counting| counting.set(true));
    let prepared = runtime.prepare(&program, &reads, &[engine.target()]);
    COUNTING.with(|counting| counting.set(false));
    let allocated = BYTES.with(Cell::get);
    let prepared = prepared.unwrap();

    let results = runtime
        .run(&mut [&mut engine], &prepared, &reads)
        .unwrap()
        .into_iter()
        .take(3)
        .map(|output| output.into_tensor(&mut engine).unwrap())
        .collect::<Vec<_>>();
    assert_eq!(
        results[0].as_slice::<f64>().unwrap(),
        [-1.0, -2.0, -3.0, -4.0]
    );
    assert_eq!(results[1].as_slice::<f64>().unwrap(), [10.0]);
    assert_eq!(results[2].as_slice::<f64>().unwrap(), [4.0, 3.0, 2.0, 1.0]);

    (allocated, prepared)
}

/// Prepare `op_count` independent operations over `input_count` rank-4 inputs
/// (`[2, 2, 2, 2]`), where the first `reverse_count` operations are indexing
/// (`reverse`) and the rest are reductions (`reduce_sum`).
///
/// Neither family participates in elementwise fusion. `reduce_sum` specializes
/// inputs on dtype and rank only; adding at least one `reverse` widens the
/// single shared projection to record all 4 concrete dimensions per input.
fn prepare_rank4_retained_bytes(
    op_count: usize,
    input_count: usize,
    reverse_count: usize,
) -> usize {
    let shape = [2usize, 2, 2, 2];
    let elem_count: usize = shape.iter().product();
    let trace = TraceContext::new();
    let inputs = (0..input_count)
        .map(|_| trace.input_concrete_shape(DType::F64, &shape).unwrap())
        .collect::<Vec<_>>();
    let outputs = (0..op_count)
        .map(|k| {
            let input = &inputs[k % input_count];
            if k < reverse_count {
                input.reverse(&[0])
            } else {
                input.reduce_sum(Some(&[0]))
            }
            .unwrap()
        })
        .collect::<Vec<_>>();
    let program = GraphCompiler::new()
        .compile(
            &outputs.iter().collect::<Vec<_>>(),
            &inputs.iter().collect::<Vec<_>>(),
        )
        .unwrap();
    let values = (0..elem_count).map(|i| i as f64).collect::<Vec<_>>();
    let data = (0..input_count)
        .map(|_| Tensor::from_vec_col_major(shape.to_vec(), values.clone()).unwrap())
        .collect::<Vec<_>>();
    let reads = data.iter().map(TensorRead::from_tensor).collect::<Vec<_>>();
    let engine = CpuEngine::serial();
    let mut builder = Runtime::builder();
    builder
        .register_engine(tenferro_cpu::runtime_engine_registration(&engine).unwrap())
        .unwrap();
    let runtime = builder.build().unwrap();

    runtime
        .prepare(&program, &reads, &[engine.target()])
        .unwrap()
        .retained_bytes()
}

const FEW_OPS: usize = 96;
const MANY_OPS: usize = 384;
const FEW_INPUTS: usize = 3;
const MANY_INPUTS: usize = 256;

#[test]
fn preparation_allocations_per_operation_do_not_depend_on_the_input_count() {
    let per_op = |inputs| {
        let (few, _) = prepare_mixed(FEW_OPS, inputs);
        let (many, _) = prepare_mixed(MANY_OPS, inputs);
        (many - few) / (MANY_OPS - FEW_OPS)
    };
    let narrow = per_op(FEW_INPUTS);
    let wide = per_op(MANY_INPUTS);
    let added_inputs = MANY_INPUTS - FEW_INPUTS;
    let growth = wide.saturating_sub(narrow);
    // Per-operation allocation must be independent of input count: even with
    // 253 additional inputs, amortized container growth must stay below 0.1 B
    // per operation per added input (one projection copy per operation would
    // add >100 B per operation per added input).
    assert!(
        growth * 10 < added_inputs,
        "allocated bytes per operation grew with the input count: {narrow} B/op at \
         {FEW_INPUTS} inputs, {wide} B/op at {MANY_INPUTS} inputs \
         (marginal {:.3} B/op/input)",
        growth as f64 / added_inputs as f64,
    );
}

#[test]
fn retained_bytes_count_the_projection_once() {
    // 1. Adding operations retains the exact same bytes regardless of input
    //    count, so 0 per-input bytes are charged per operation.
    let op_growth = |inputs| {
        let (_, few) = prepare_mixed(FEW_OPS, inputs);
        let (_, many) = prepare_mixed(MANY_OPS, inputs);
        many.retained_bytes() - few.retained_bytes()
    };
    assert_eq!(op_growth(FEW_INPUTS), op_growth(MANY_INPUTS));

    // 2. Widening the program from rank-only (`reduce_sum`) to concrete
    //    dimensions (one `reverse` op) changes the single op's own metadata by
    //    an input-count-independent constant and adds `RANK` concrete
    //    dimensions to every input in the specialization projection. Taking the
    //    difference across `MANY_INPUTS` vs `FEW_INPUTS` cancels every
    //    non-projection structure and isolates the exact projection bytes:
    //    a missing projection gives 0, a doubled projection gives 2x, and a
    //    single projection gives exactly 1x.
    const RANK: usize = 4;
    let widen_delta = |inputs| {
        let with_reverse = prepare_rank4_retained_bytes(FEW_OPS, inputs, 1);
        let without_reverse = prepare_rank4_retained_bytes(FEW_OPS, inputs, 0);
        isize::try_from(with_reverse).unwrap() - isize::try_from(without_reverse).unwrap()
    };
    let projection_bytes_per_input = RANK * (size_of::<u32>() + size_of::<(u32, usize)>());
    let expected_projection_delta =
        isize::try_from((MANY_INPUTS - FEW_INPUTS) * projection_bytes_per_input).unwrap();
    assert_eq!(
        widen_delta(MANY_INPUTS) - widen_delta(FEW_INPUTS),
        expected_projection_delta,
        "specialization projection must be counted exactly once (not 0x or 2x)"
    );

    // 3. Adding a second indexing operation must not charge a second projection.
    let second_reverse_delta = |inputs| {
        let two = prepare_rank4_retained_bytes(FEW_OPS, inputs, 2);
        let one = prepare_rank4_retained_bytes(FEW_OPS, inputs, 1);
        isize::try_from(two).unwrap() - isize::try_from(one).unwrap()
    };
    assert_eq!(
        second_reverse_delta(MANY_INPUTS),
        second_reverse_delta(FEW_INPUTS),
        "a second indexing op must add 0 per-input projection bytes"
    );
}
