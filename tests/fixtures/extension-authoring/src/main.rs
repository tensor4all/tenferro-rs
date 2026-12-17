use std::alloc::{GlobalAlloc, Layout, System};
use std::any::Any;
use std::error::Error as StdError;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;

use tenferro_cpu::CpuEngine;
use tenferro_runtime::extension::{
    apply, define_extension_runtime, execute_fusible_body, ExtensionAliasDeclaration,
    ExtensionCacheStore, ExtensionEffectDeclaration, ExtensionExecutionContext, ExtensionOp,
    ExtensionShapeContext, SymDim,
};
use tenferro_runtime::{
    CompiledGraph, CoreCapabilityKind, DType, ErasedExecutionContext, Error,
    ExecutionContextIdentity, ExecutionContextMismatch, ExecutionEngine, GraphCompiler,
    PrepareError, ProviderContractError, Runtime, RuntimeFailureReasonRef, Tensor, TraceContext,
};
use tenferro_tensor::backend::{ElementwiseFusionInst, ElementwiseFusionOp, ElementwiseFusionPlan};
use tenferro_tensor::{
    BackendStorageHandle, Engine, Placement, StorageBuffer, TensorRead, TensorView, TypedTensor,
    TypedTensorView,
};

const IDENTITY_FAMILY: &str = "fixture.identity.v1";
const SECOND_FAMILY: &str = "fixture.second.v1";
const BORROWED_FAMILY: &str = "fixture.borrowed.v1";
const POOLED_FAMILY: &str = "fixture.pooled.v1";
const FUSIBLE_FAMILY: &str = "fixture.fusible.v1";

struct CountingAllocator;

static COUNT_ALLOCATIONS: AtomicBool = AtomicBool::new(false);
static ALLOCATED_BYTES: AtomicUsize = AtomicUsize::new(0);
static BORROWED_CALLBACKS: AtomicUsize = AtomicUsize::new(0);
static MATERIALIZATION_CALLBACKS: AtomicUsize = AtomicUsize::new(0);
static BORROWED_POINTERS: [AtomicUsize; 4] = [const { AtomicUsize::new(0) }; 4];
static POOLED_CALLBACKS: AtomicUsize = AtomicUsize::new(0);
static POOLED_POINTER: AtomicUsize = AtomicUsize::new(0);
static FUSIBLE_CALLBACKS: AtomicUsize = AtomicUsize::new(0);

// SAFETY: this allocator forwards every operation to the standard allocator and
// only records allocation sizes for the single-threaded fixture measurements.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if COUNT_ALLOCATIONS.load(Ordering::Relaxed) {
            ALLOCATED_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        }
        // SAFETY: the layout is forwarded unchanged to the standard allocator.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        // SAFETY: the pointer and layout came from the corresponding allocator.
        unsafe { System.dealloc(pointer, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

macro_rules! identity_op {
    ($name:ident, $family:expr, $inputs:expr) => {
        #[derive(Clone, Debug)]
        struct $name;

        impl ExtensionOp for $name {
            fn family_id(&self) -> &'static str {
                $family
            }

            fn payload_hash(&self, state: &mut dyn std::hash::Hasher) {
                state.write_u8(0);
            }

            fn payload_eq(&self, other: &dyn ExtensionOp) -> bool {
                other.as_any().is::<Self>()
            }

            fn clone_arc(&self) -> Arc<dyn ExtensionOp> {
                Arc::new(self.clone())
            }

            fn as_any(&self) -> &dyn Any {
                self
            }

            fn input_count(&self) -> usize {
                $inputs
            }

            fn output_count(&self) -> usize {
                1
            }

            fn semantic_effects(&self) -> ExtensionEffectDeclaration<'_> {
                ExtensionEffectDeclaration::Declared(&[])
            }

            fn semantic_aliases(&self) -> ExtensionAliasDeclaration<'_> {
                ExtensionAliasDeclaration::AllFresh
            }

            fn infer_output_meta(
                &self,
                context: &mut ExtensionShapeContext<'_>,
            ) -> tenferro_tensor::Result<Vec<(DType, Vec<SymDim>)>> {
                Ok(vec![(
                    context.input_dtype(0)?,
                    context.input_shape(0)?.to_vec(),
                )])
            }
        }
    };
}

identity_op!(IdentityOp, IDENTITY_FAMILY, 1);
identity_op!(SecondOp, SECOND_FAMILY, 1);
identity_op!(BorrowedOp, BORROWED_FAMILY, 4);
identity_op!(PooledOp, POOLED_FAMILY, 1);
// Reuse the registered family ID with a different payload type so dispatch
// reaches the family's engine and returns its typed WrongOperationFamily error.
identity_op!(WrongFamilyOp, IDENTITY_FAMILY, 1);

/// `x * tanh(x)`: the one constructor of the fusible op's body, used by both
/// the standalone kernel (through `execute_fusible_body`) and the planner's splice
/// (tenferro-rs#3181 D4, `docs/spec/extension-op.md` §4).
fn fusible_body(dtype: DType) -> ElementwiseFusionPlan {
    ElementwiseFusionPlan::new(
        dtype,
        1,
        vec![2],
        vec![
            ElementwiseFusionInst::new(ElementwiseFusionOp::Tanh, vec![0]),
            ElementwiseFusionInst::new(ElementwiseFusionOp::Multiply, vec![0, 1]),
        ],
    )
}

#[derive(Clone, Debug)]
struct FusibleOp;

impl ExtensionOp for FusibleOp {
    fn family_id(&self) -> &'static str {
        FUSIBLE_FAMILY
    }

    fn payload_hash(&self, state: &mut dyn std::hash::Hasher) {
        state.write_u8(0);
    }

    fn payload_eq(&self, other: &dyn ExtensionOp) -> bool {
        other.as_any().is::<Self>()
    }

    fn clone_arc(&self) -> Arc<dyn ExtensionOp> {
        Arc::new(self.clone())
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

    fn semantic_effects(&self) -> ExtensionEffectDeclaration<'_> {
        ExtensionEffectDeclaration::Declared(&[])
    }

    fn semantic_aliases(&self) -> ExtensionAliasDeclaration<'_> {
        ExtensionAliasDeclaration::AllFresh
    }

    fn infer_output_meta(
        &self,
        context: &mut ExtensionShapeContext<'_>,
    ) -> tenferro_tensor::Result<Vec<(DType, Vec<SymDim>)>> {
        Ok(vec![(
            context.input_dtype(0)?,
            context.input_shape(0)?.to_vec(),
        )])
    }

    fn fusible_elementwise_body(&self, dtype: DType) -> Option<ElementwiseFusionPlan> {
        (dtype == DType::F64).then(|| fusible_body(dtype))
    }
}

fn execute_fusible<B: Engine + ?Sized>(
    op: &FusibleOp,
    inputs: &[TensorRead<'_>],
    context: &mut ExtensionExecutionContext<'_, B>,
) -> tenferro_tensor::Result<Vec<Tensor>> {
    FUSIBLE_CALLBACKS.fetch_add(1, Ordering::SeqCst);
    execute_fusible_body(op, inputs, context.backend_mut())
}

fn execute_identity<B: Engine + ?Sized>(
    _op: &IdentityOp,
    inputs: &[TensorRead<'_>],
    context: &mut ExtensionExecutionContext<'_, B>,
) -> tenferro_tensor::Result<Vec<Tensor>> {
    Ok(vec![context
        .backend_mut()
        .to_contiguous_read(inputs[0].clone())?])
}

fn execute_second<B: Engine + ?Sized>(
    _op: &SecondOp,
    inputs: &[TensorRead<'_>],
    context: &mut ExtensionExecutionContext<'_, B>,
) -> tenferro_tensor::Result<Vec<Tensor>> {
    MATERIALIZATION_CALLBACKS.fetch_add(1, Ordering::SeqCst);
    let materialized = context
        .backend_mut()
        .to_contiguous_read(inputs[0].clone())?;
    let _values = materialized.as_slice::<f64>()?;
    Ok(vec![materialized])
}

fn sum_four(slices: [&[f64]; 4], shape: &[usize]) -> tenferro_tensor::Result<Tensor> {
    let data = (0..slices[0].len())
        .map(|index| slices[0][index] + slices[1][index] + slices[2][index] + slices[3][index])
        .collect();
    Tensor::from_vec_col_major(shape.to_vec(), data)
}

fn execute_borrowed<B: Engine + ?Sized>(
    _op: &BorrowedOp,
    inputs: &[TensorRead<'_>],
    _context: &mut ExtensionExecutionContext<'_, B>,
) -> tenferro_tensor::Result<Vec<Tensor>> {
    BORROWED_CALLBACKS.fetch_add(1, Ordering::SeqCst);
    let slices = [
        inputs[0].as_slice::<f64>()?,
        inputs[1].as_slice::<f64>()?,
        inputs[2].as_slice::<f64>()?,
        inputs[3].as_slice::<f64>()?,
    ];
    for (slot, values) in slices.iter().enumerate() {
        BORROWED_POINTERS[slot].store(values.as_ptr() as usize, Ordering::SeqCst);
    }
    Ok(vec![sum_four(slices, inputs[0].shape())?])
}

fn execute_host_only<B: Engine + ?Sized>(
    _op: &IdentityOp,
    inputs: &[TensorRead<'_>],
    _context: &mut ExtensionExecutionContext<'_, B>,
) -> tenferro_tensor::Result<Vec<Tensor>> {
    let values = inputs[0].as_slice::<f64>()?;
    Ok(vec![Tensor::from_vec_col_major(
        inputs[0].shape().to_vec(),
        values.to_vec(),
    )?])
}

/// Doubles the input into an output taken from the engine's buffer pool (#2694 step 2).
///
/// The kernel is generic over the engine, as `define_extension_runtime!` requires, and reaches
/// the CPU engine through the public `tenferro_cpu::with_cpu_engine`; on any other engine it
/// keeps the portable path that builds a fresh host tensor.
fn execute_pooled<B: Engine + ?Sized>(
    _op: &PooledOp,
    inputs: &[TensorRead<'_>],
    context: &mut ExtensionExecutionContext<'_, B>,
) -> tenferro_tensor::Result<Vec<Tensor>> {
    let values = inputs[0].as_slice::<f64>()?;
    let shape = inputs[0].shape().to_vec();
    let pooled = tenferro_cpu::with_cpu_engine(context.backend_mut(), |cpu| {
        POOLED_CALLBACKS.fetch_add(1, Ordering::SeqCst);
        let mut output = cpu.uninit_output::<f64>(shape.clone())?;
        let slots = output.as_uninit_slice_mut();
        POOLED_POINTER.store(slots.as_ptr() as usize, Ordering::SeqCst);
        for (slot, value) in slots.iter_mut().zip(values) {
            slot.write(2.0 * value);
        }
        // SAFETY: the output is compact with one slot per input element, and the loop above
        // wrote every slot.
        let typed = unsafe { output.assume_init() }?;
        Ok::<_, tenferro_tensor::Error>(Tensor::from_typed(typed))
    });
    match pooled {
        Some(output) => Ok(vec![output?]),
        None => Ok(vec![Tensor::from_vec_col_major(
            shape,
            values.iter().map(|value| 2.0 * value).collect(),
        )?]),
    }
}

mod identity_runtime {
    use super::*;

    define_extension_runtime! {
        runtime = IdentityRuntime,
        family_id = IDENTITY_FAMILY,
        op_type = IdentityOp,
        execute_reads = execute_identity,
    }
}

mod second_runtime {
    use super::*;

    define_extension_runtime! {
        runtime = SecondRuntime,
        family_id = SECOND_FAMILY,
        op_type = SecondOp,
        execute_reads = execute_second,
    }
}

mod borrowed_runtime {
    use super::*;

    define_extension_runtime! {
        runtime = BorrowedRuntime,
        family_id = BORROWED_FAMILY,
        op_type = BorrowedOp,
        execute_reads = execute_borrowed,
    }
}

mod pooled_runtime {
    use super::*;

    define_extension_runtime! {
        runtime = PooledRuntime,
        family_id = POOLED_FAMILY,
        op_type = PooledOp,
        execute_reads = execute_pooled,
    }
}

mod fusible_runtime {
    use super::*;

    define_extension_runtime! {
        runtime = FusibleRuntime,
        family_id = FUSIBLE_FAMILY,
        op_type = FusibleOp,
        execute_reads = execute_fusible,
    }
}

#[cfg(feature = "autodiff")]
mod autodiff_window;
mod cpu_helpers;
#[cfg(feature = "cuda")]
mod cuda_window;

fn compile_op(
    op: Arc<dyn ExtensionOp>,
) -> tenferro_runtime::Result<tenferro_runtime::CompiledGraph> {
    // A traced value belongs to the context that created it, so the fixture
    // creates its inputs through the context it compiles.
    let trace = TraceContext::new();
    let input = trace.input_concrete_shape(DType::F64, &[2])?;
    let output = apply(op, &[&input])?.remove(0);
    let program = GraphCompiler::new().compile(&[&output], &[&input])?;
    Ok(program)
}

fn compile_borrowed_op() -> tenferro_runtime::Result<tenferro_runtime::CompiledGraph> {
    let trace = TraceContext::new();
    let inputs = (0..4)
        .map(|_| trace.input_concrete_shape(DType::F64, &[1024]))
        .collect::<tenferro_runtime::Result<Vec<_>>>()?;
    let output = apply(
        Arc::new(BorrowedOp),
        &[&inputs[0], &inputs[1], &inputs[2], &inputs[3]],
    )?
    .remove(0);
    let declared = inputs.iter().collect::<Vec<_>>();
    GraphCompiler::new().compile(&[&output], &declared)
}

fn measure_allocated_bytes(call: impl FnOnce()) -> usize {
    ALLOCATED_BYTES.store(0, Ordering::SeqCst);
    COUNT_ALLOCATIONS.store(true, Ordering::SeqCst);
    call();
    COUNT_ALLOCATIONS.store(false, Ordering::SeqCst);
    ALLOCATED_BYTES.load(Ordering::SeqCst)
}

fn has_missing_family(error: &(dyn StdError + 'static)) -> bool {
    let mut current = Some(error);
    while let Some(source) = current {
        if matches!(
            source.downcast_ref::<PrepareError>(),
            Some(PrepareError::MissingExtension {
                family_id: IDENTITY_FAMILY,
            })
        ) {
            return true;
        }
        current = source.source();
    }
    false
}

fn has_wrong_family(error: &(dyn StdError + 'static)) -> bool {
    let mut current = Some(error);
    while let Some(source) = current {
        if matches!(
            source.downcast_ref::<PrepareError>(),
            Some(PrepareError::ProviderContract {
                source: ProviderContractError::WrongOperationFamily {
                    expected: CoreCapabilityKind::Elementwise,
                    operation: IDENTITY_FAMILY,
                },
            })
        ) {
            return true;
        }
        current = source.source();
    }
    false
}

fn run_on_engine(
    runtime: &Runtime,
    engine: &mut CpuEngine,
    program: &CompiledGraph,
    inputs: &[&Tensor],
) -> tenferro_runtime::Result<Vec<Tensor>> {
    let reads: Vec<TensorRead<'_>> = inputs
        .iter()
        .map(|tensor| TensorRead::from_tensor(tensor))
        .collect();
    let target = engine.target();
    let prepared = runtime.prepare(program, &reads, std::slice::from_ref(&target))?;
    let outputs = runtime.run(&mut [engine], &prepared, &reads)?;
    outputs
        .into_iter()
        .map(|output| {
            output
                .into_tensor(engine)
                .map_err(tenferro_runtime::Error::from)
        })
        .collect()
}

/// A fusible body is spliced into its neighbouring region (the extension kernel
/// is not called) and matches the standalone kernel bit for bit.
fn check_fusible_body(runtime: &Runtime, backend: &mut CpuEngine) -> Result<(), Box<dyn StdError>> {
    // Above the CPU fused executor's element floor, so the region fuses.
    let len = 32 * 1024;
    let compile = |splice: bool| -> tenferro_runtime::Result<CompiledGraph> {
        let trace = TraceContext::new();
        let input = trace.input_concrete_shape(DType::F64, &[len])?;
        let operand = if splice { input.neg()? } else { input.clone() };
        let output = apply(Arc::new(FusibleOp), &[&operand])?.remove(0);
        GraphCompiler::new().compile(&[&output], &[&input])
    };
    let values = (0..len)
        .map(|index| index as f64 / len as f64 * 4.0 - 2.0)
        .collect::<Vec<_>>();
    let x = Tensor::from_vec_col_major(vec![len], values.clone())?;
    let minus_x =
        Tensor::from_vec_col_major(vec![len], values.iter().map(|value| -value).collect())?;

    let standalone = run_on_engine(runtime, backend, &compile(false)?, &[&minus_x])?.remove(0);
    assert_eq!(FUSIBLE_CALLBACKS.load(Ordering::SeqCst), 1);
    let spliced = run_on_engine(runtime, backend, &compile(true)?, &[&x])?.remove(0);
    assert_eq!(
        FUSIBLE_CALLBACKS.load(Ordering::SeqCst),
        1,
        "the body is spliced into the neg region"
    );
    let bits = |tensor: &Tensor| -> tenferro_tensor::Result<Vec<u64>> {
        Ok(tensor
            .as_slice::<f64>()?
            .iter()
            .map(|value| value.to_bits())
            .collect())
    };
    assert_eq!(bits(&standalone)?, bits(&spliced)?);
    Ok(())
}

#[path = "../../../../crates/tenferro-runtime/src/api_ops_example.rs"]
mod registry;

fn main() -> Result<(), Box<dyn StdError>> {
    registry::main();
    let mut backend = CpuEngine::serial();
    let engine_id = tenferro_cpu::runtime_engine_id()?;
    let mut builder = Runtime::builder();
    builder.register_engine(tenferro_cpu::runtime_engine_registration(&backend)?)?;
    builder.install_extension_module(identity_runtime::extension_module::<CpuEngine>(
        engine_id.clone(),
    )?)?;
    builder.install_extension_module(second_runtime::extension_module::<CpuEngine>(
        engine_id.clone(),
    )?)?;
    builder.install_extension_module(borrowed_runtime::extension_module::<CpuEngine>(
        engine_id.clone(),
    )?)?;
    builder.install_extension_module(pooled_runtime::extension_module::<CpuEngine>(
        engine_id.clone(),
    )?)?;
    builder.install_extension_module(fusible_runtime::extension_module::<CpuEngine>(engine_id)?)?;
    let runtime = builder.build()?;

    let program = compile_op(Arc::new(IdentityOp))?;
    let input = Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0])?;
    let output = run_on_engine(&runtime, &mut backend, &program, &[&input])?.remove(0);
    assert_eq!(output.as_slice::<f64>()?, &[1.0, 2.0]);

    // Pooled host output through the runtime: the kernel takes its output from the caller's
    // engine pool, and dropping the result returns the storage to that pool.
    let pooled_program = compile_op(Arc::new(PooledOp))?;
    let pooled_input = Tensor::from_vec_col_major(vec![2], vec![1.5_f64, -2.0])?;
    let pooled =
        run_on_engine(&runtime, &mut backend, &pooled_program, &[&pooled_input])?.remove(0);
    assert_eq!(POOLED_CALLBACKS.load(Ordering::SeqCst), 1);
    assert_eq!(pooled.as_slice::<f64>()?, &[3.0, -4.0]);
    assert_eq!(
        pooled.as_slice::<f64>()?.as_ptr() as usize,
        POOLED_POINTER.load(Ordering::SeqCst),
        "the runtime must hand back the pooled storage the kernel wrote"
    );
    let retained_before = backend.buffer_pool_len();
    drop(pooled);
    assert_eq!(backend.buffer_pool_len(), retained_before + 1);

    check_fusible_body(&runtime, &mut backend)?;
    cpu_helpers::check()?;

    #[cfg(feature = "autodiff")]
    autodiff_window::check()?;
    #[cfg(feature = "cuda")]
    cuda_window::check()?;

    let borrowed_program = compile_borrowed_op()?;
    let borrowed_inputs = (0..4)
        .map(|input| {
            Tensor::from_vec_col_major(
                vec![1024],
                (0..1024)
                    .map(|index| (input + index) as f64)
                    .collect::<Vec<_>>(),
            )
        })
        .collect::<tenferro_tensor::Result<Vec<_>>>()?;
    let borrowed_refs = borrowed_inputs.iter().collect::<Vec<_>>();
    run_on_engine(&runtime, &mut backend, &borrowed_program, &borrowed_refs)?;
    let caller_pointers = borrowed_inputs
        .iter()
        .map(|input| input.as_slice::<f64>().unwrap().as_ptr() as usize)
        .collect::<Vec<_>>();
    let mut borrowed_backend = CpuEngine::serial();
    let mut borrowed_caches = ExtensionCacheStore::new();
    let borrowed_reads = borrowed_inputs
        .iter()
        .map(TensorRead::from_tensor)
        .collect::<Vec<_>>();
    let direct_slices = [
        borrowed_inputs[0].as_slice::<f64>()?,
        borrowed_inputs[1].as_slice::<f64>()?,
        borrowed_inputs[2].as_slice::<f64>()?,
        borrowed_inputs[3].as_slice::<f64>()?,
    ];
    // The extension context borrows the caller-held engine, never a session owner.
    let (output_baseline_bytes, borrowed_bytes) = {
        let mut borrowed_context =
            ExtensionExecutionContext::new(&mut borrowed_backend, &mut borrowed_caches);
        execute_borrowed(&BorrowedOp, &borrowed_reads, &mut borrowed_context)?;
        let output_baseline_bytes = measure_allocated_bytes(|| {
            let output = sum_four(direct_slices, &[1024]).expect("baseline output should build");
            assert_eq!(output.as_slice::<f64>().unwrap()[0], 6.0);
        });
        let borrowed_bytes = measure_allocated_bytes(|| {
            let output = execute_borrowed(&BorrowedOp, &borrowed_reads, &mut borrowed_context)
                .expect("borrowed extension should execute");
            assert_eq!(output[0].as_slice::<f64>().unwrap()[0], 6.0);
        });
        (output_baseline_bytes, borrowed_bytes)
    };
    assert_eq!(BORROWED_CALLBACKS.load(Ordering::SeqCst), 3);
    assert_eq!(MATERIALIZATION_CALLBACKS.load(Ordering::SeqCst), 0);
    for (slot, pointer) in caller_pointers.iter().copied().enumerate() {
        assert_eq!(BORROWED_POINTERS[slot].load(Ordering::SeqCst), pointer);
    }
    let input_bytes = 1024 * std::mem::size_of::<f64>();
    assert!(
        borrowed_bytes < output_baseline_bytes + input_bytes,
        "borrowed path allocated {borrowed_bytes} bytes versus {output_baseline_bytes} output-baseline bytes for {input_bytes}-byte inputs"
    );

    let mut materialize_backend = CpuEngine::serial();
    let mut materialize_caches = ExtensionCacheStore::new();
    let noncompact_data = vec![1.0_f64; 2048];
    let noncompact_view = TensorView::F64(TypedTensorView::from_slice(
        [1024],
        [2],
        0,
        &noncompact_data,
    )?);
    let noncompact_read = TensorRead::from_view(noncompact_view);
    MATERIALIZATION_CALLBACKS.store(0, Ordering::SeqCst);
    let materialized_bytes = {
        let mut materialize_context =
            ExtensionExecutionContext::new(&mut materialize_backend, &mut materialize_caches);
        measure_allocated_bytes(|| {
            execute_second(
                &SecondOp,
                std::slice::from_ref(&noncompact_read),
                &mut materialize_context,
            )
            .expect("explicit materialization should execute");
        })
    };
    assert_eq!(MATERIALIZATION_CALLBACKS.load(Ordering::SeqCst), 1);
    assert!(
        materialized_bytes >= input_bytes,
        "explicit materialization allocated {materialized_bytes} bytes for {input_bytes}-byte input"
    );

    let backend_tensor = Tensor::from_typed::<f64>(TypedTensor::<f64>::from_buffer_col_major(
        vec![2],
        StorageBuffer::Backend(Box::new(BackendStorageHandle::<f64>::new_with_len(1709, 2))),
        Placement::default(),
    )?);
    let mut host_caches = ExtensionCacheStore::new();
    let host_error = {
        let mut host_context = ExtensionExecutionContext::new(&mut backend, &mut host_caches);
        execute_host_only(
            &IdentityOp,
            &[TensorRead::from_tensor(&backend_tensor)],
            &mut host_context,
        )
        .expect_err("host-only typed access must reject backend-owned input")
    };
    assert!(matches!(
        host_error,
        tenferro_tensor::Error::RuntimeState { .. }
    ));
    assert!(host_error.to_string().contains("download explicitly first"));

    let mut missing_builder = Runtime::builder();
    missing_builder.register_engine(tenferro_cpu::runtime_engine_registration(&backend)?)?;
    let missing_runtime = missing_builder.build()?;
    let missing = run_on_engine(&missing_runtime, &mut backend, &program, &[&input])
        .expect_err("an unregistered extension family must fail");
    assert!(matches!(
        missing,
        Error::RuntimeStateSource { .. } | Error::Extension { .. }
    ));
    assert!(has_missing_family(&missing), "{missing:?}");
    assert_eq!(
        missing.reason(),
        RuntimeFailureReasonRef::MissingExtension {
            family: IDENTITY_FAMILY
        }
    );

    let wrong_family_program = compile_op(Arc::new(WrongFamilyOp))?;
    let wrong_family = run_on_engine(&runtime, &mut backend, &wrong_family_program, &[&input])
        .expect_err("an engine receiving the wrong concrete family must fail");
    assert!(has_wrong_family(&wrong_family), "{wrong_family:?}");

    let mut erased_value = 7_u32;
    let mismatch = ErasedExecutionContext::new(&mut erased_value)
        .downcast_mut::<u64>(ExecutionContextIdentity::of::<u64>())
        .expect_err("a wrong execution context must stay typed");
    assert_eq!(
        mismatch,
        ExecutionContextMismatch {
            expected: ExecutionContextIdentity::of::<u64>(),
            actual: ExecutionContextIdentity::of::<u32>(),
        }
    );

    Ok(())
}
