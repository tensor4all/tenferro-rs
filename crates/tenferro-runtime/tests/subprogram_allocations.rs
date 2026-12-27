//! Calling a sub-program again allocates no buffer of the size of its values:
//! intermediates and outputs come from the engine's pool
//! (`docs/design/subprograms.md`).

use std::{
    alloc::{GlobalAlloc, Layout, System},
    any::Any,
    error::Error as StdError,
    hash::Hasher,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
};

use tenferro_cpu::CpuEngine;
use tenferro_runtime::extension::{
    define_extension_runtime, ExtensionAliasDeclaration, ExtensionEffectDeclaration, ExtensionOp,
    ExtensionShapeContext,
};
use tenferro_runtime::{
    DType, ExecutionEngine, ExtensionExecutionContext, GraphCompiler, Runtime, SymDim, Tensor,
    TensorRead, TraceContext,
};
use tenferro_tensor::TensorWrite;

const FAMILY: &str = "tenferro-tests.repeat.v1";
/// Entries of the vector; only allocations at least this large are counted.
const LEN: usize = 1 << 14;
const BYTES: usize = LEN * size_of::<f64>();

struct Counting;

static LARGE: AtomicUsize = AtomicUsize::new(0);

// SAFETY: every method forwards to `System` with its arguments unchanged.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if layout.size() >= BYTES {
            LARGE.fetch_add(1, Ordering::SeqCst);
        }
        // SAFETY: the caller upholds the contract of `alloc`.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        // SAFETY: the caller upholds the contract of `dealloc`.
        unsafe { System.dealloc(pointer, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// Calls its sub-program this many times on the same operand.
#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
struct Repeat(usize);

impl ExtensionOp for Repeat {
    fn family_id(&self) -> &'static str {
        FAMILY
    }

    fn payload_hash(&self, state: &mut dyn Hasher) {
        state.write_usize(self.0);
    }

    fn payload_eq(&self, other: &dyn ExtensionOp) -> bool {
        other.as_any().downcast_ref::<Self>() == Some(self)
    }

    fn clone_arc(&self) -> Arc<dyn ExtensionOp> {
        Arc::new(*self)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn input_count(&self) -> usize {
        1
    }

    fn output_count(&self) -> usize {
        1
    }

    fn subprogram_count(&self) -> usize {
        1
    }

    fn infer_subprogram_inputs(
        &self,
        _index: usize,
        ctx: &mut ExtensionShapeContext<'_>,
    ) -> tenferro_tensor::Result<Vec<(DType, Vec<SymDim>)>> {
        Ok(vec![(ctx.input_dtype(0)?, ctx.input_shape(0)?.to_vec())])
    }

    fn infer_output_meta(
        &self,
        ctx: &mut ExtensionShapeContext<'_>,
    ) -> tenferro_tensor::Result<Vec<(DType, Vec<SymDim>)>> {
        Ok(ctx.subprogram_outputs(0)?.to_vec())
    }

    fn semantic_effects(&self) -> ExtensionEffectDeclaration<'_> {
        ExtensionEffectDeclaration::Declared(&[])
    }

    fn semantic_aliases(&self) -> ExtensionAliasDeclaration<'_> {
        ExtensionAliasDeclaration::AllFresh
    }
}

define_extension_runtime!(
    runtime = RepeatRuntime,
    family_id = FAMILY,
    op_type = Repeat,
    execute_with_subprograms = execute,
);

fn execute(
    op: &Repeat,
    inputs: &[TensorRead<'_>],
    context: &mut ExtensionExecutionContext<'_, dyn ExecutionEngine + '_>,
) -> tenferro_runtime::Result<Vec<Tensor>> {
    let mut out = Tensor::from_vec_col_major(vec![LEN], vec![0.0_f64; LEN])?;
    for _ in 0..op.0 {
        context.run_subprogram_into(0, inputs, [TensorWrite::from_tensor(&mut out)])?;
    }
    Ok(vec![out])
}

/// Large allocations made by one warm run that calls the callee `times` times.
fn large_allocations(times: usize) -> Result<usize, Box<dyn StdError>> {
    let mut engine = CpuEngine::serial();
    let mut builder = Runtime::builder();
    builder.register_engine(tenferro_cpu::runtime_engine_registration(&engine)?)?;
    builder.install_extension_module(extension_module::<CpuEngine>(
        engine.target().engine_id().clone(),
    )?)?;
    let runtime = builder.build()?;

    // Three operations, so the callee has intermediates as well as an output.
    let callee = TraceContext::record(&[(DType::F64, 1)], |_, inputs| {
        let square = inputs[0].mul(&inputs[0])?;
        Ok(vec![square.add(&inputs[0])?.neg()?])
    })?;
    let trace = TraceContext::new();
    let x = trace.input_symbolic_shape(DType::F64, 1)?;
    let outputs = trace.add_extension_with_subprograms(
        Arc::new(Repeat(times)),
        &[x.trace_value()],
        &[&callee],
    )?;
    let y = trace.derive_tensor(outputs[0])?;
    let graph = GraphCompiler::new().compile(&[&y], &[&x])?;
    let tensor = Tensor::from_vec_col_major(vec![LEN], vec![2.0_f64; LEN])?;
    let reads = [TensorRead::from_tensor(&tensor)];
    let prepared = runtime.prepare(&graph, &reads, &[engine.target()])?;
    let mut run = || {
        runtime.run(
            &mut [&mut engine as &mut dyn ExecutionEngine],
            &prepared,
            &reads,
        )
    };
    let warm_up = run()?;
    assert_eq!(warm_up[0].read().as_slice::<f64>()?, vec![-6.0; LEN]);
    drop(warm_up);
    drop(run()?);

    let before = LARGE.load(Ordering::SeqCst);
    let results = run()?;
    let after = LARGE.load(Ordering::SeqCst);
    drop(results);
    Ok(after - before)
}

#[test]
fn a_call_after_the_first_allocates_no_buffer() -> Result<(), Box<dyn StdError>> {
    let once = large_allocations(1)?;
    let often = large_allocations(64)?;
    // The counter sees the buffer `execute` creates; the calls add nothing.
    assert!(once >= 1);
    assert_eq!(often, once, "large allocations per run: {once} and {often}");
    Ok(())
}
