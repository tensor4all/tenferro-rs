//! Preparation must be linear in operations plus program inputs (#3312).
//!
//! The specialization projection holds one entry per program input. A copy of it
//! (or of the per-input requirements) per operation makes the cost of one more
//! operation grow with the input count. These tests measure exactly that cross
//! term, in allocated bytes and in retained bytes, on fixed programs.
//!
//! Every operation reads one input and writes one output, so shape metadata does
//! not grow with the input count and cannot hide or imitate the cross term.
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use tenferro_cpu::CpuEngine;
use tenferro_runtime::{DType, ExecutionEngine, GraphCompiler, Runtime, Tensor, TraceContext};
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

struct Cost {
    allocated: usize,
    retained: usize,
}

/// Prepare `op_count` operations over `input_count` inputs of shape `[4]`.
///
/// The operations cycle through the elementwise, reduction and indexing
/// families, so preparation also walks the specialization redirect that the
/// indexing family asks for.
fn prepare_cost(op_count: usize, input_count: usize) -> Cost {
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

    Cost {
        allocated,
        retained: prepared.retained_bytes(),
    }
}

const FEW_OPS: usize = 96;
const MANY_OPS: usize = 384;
const FEW_INPUTS: usize = 3;
const MANY_INPUTS: usize = 96;

#[test]
fn preparation_allocations_per_operation_do_not_depend_on_the_input_count() {
    let per_op = |inputs| {
        let few = prepare_cost(FEW_OPS, inputs).allocated;
        let many = prepare_cost(MANY_OPS, inputs).allocated;
        (many - few) / (MANY_OPS - FEW_OPS)
    };
    let narrow = per_op(FEW_INPUTS);
    let wide = per_op(MANY_INPUTS);
    // One copy of the projection per operation would add at least one byte per
    // input per operation many times over; amortized container growth does not.
    assert!(
        wide < narrow + MANY_INPUTS,
        "allocated bytes per operation grew with the input count: {narrow} B at \
         {FEW_INPUTS} inputs, {wide} B at {MANY_INPUTS} inputs"
    );
}

#[test]
fn retained_bytes_count_the_projection_once() {
    let growth =
        |inputs| prepare_cost(MANY_OPS, inputs).retained - prepare_cost(FEW_OPS, inputs).retained;
    // What the extra operations retain is the same whatever the input count, so
    // nothing per input is charged per operation...
    assert_eq!(growth(FEW_INPUTS), growth(MANY_INPUTS));
    // ...while the one projection, which grows with the inputs, is charged.
    assert!(
        prepare_cost(FEW_OPS, MANY_INPUTS).retained > prepare_cost(FEW_OPS, FEW_INPUTS).retained
    );
}
