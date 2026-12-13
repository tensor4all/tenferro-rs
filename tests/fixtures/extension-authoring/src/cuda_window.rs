//! The public GPU window for vendor libraries (#2694 step 3), as a downstream extension uses it.
//!
//! An extension kernel generic over its engine recognizes a CUDA engine with
//! `tenferro_gpu::cuda::raw::with_cuda_engine`, keys its vendor plans by
//! `CudaEngine::runtime_identity`, and enqueues its work on `Session::stream` with the device
//! pointers `Session::tensor` / `Session::alloc_output_uninit` give. Nothing here is
//! `#[doc(hidden)]`. Without a usable device the check only proves that the window compiles.

use std::collections::HashMap;

use tenferro_gpu::cuda::raw::with_cuda_engine;
use tenferro_gpu::cuda::{gpu_available, CudaDeviceId, CudaEngine, CudaRuntimeIdentity};
use tenferro_runtime::extension::ExtensionExecutionContext;
use tenferro_runtime::ExtensionCacheStore;
use tenferro_tensor::{Engine, TypedTensor};

const OP: &str = "fixture.vendor_copy";

/// Copies a device tensor through the engine's stream as a vendor call would, and returns the
/// host values read back on the same session. `None` when the engine is not a CUDA engine.
fn vendor_copy<B: Engine + ?Sized>(
    context: &mut ExtensionExecutionContext<'_, B>,
    plans: &mut HashMap<CudaRuntimeIdentity, u64>,
    values: &[f64],
) -> Option<tenferro_tensor::Result<Vec<f64>>> {
    with_cuda_engine(context.backend_mut(), |cuda| {
        let identity = cuda.runtime_identity();
        cuda.with_raw(OP, |session| {
            // A vendor plan is bound to the stream and cached per runtime.
            let stream = session.stream().raw_handle();
            let cached = *plans.entry(identity).or_insert(stream);
            assert_eq!(cached, stream, "one runtime keeps one stream");

            let staged = session.upload_bytes(f64_bytes(values), OP)?;
            let input: TypedTensor<f64> = session.alloc_output(&[values.len()])?;
            let input_ref = session.tensor_mut(&input)?;
            let output = session.alloc_output_uninit::<f64>(&[values.len()])?;
            // SAFETY: every pointer is an allocation of this session's engine, each copy covers
            // exactly the allocation's bytes, and the copies are enqueued on the session stream
            // before the download below reads them.
            let output = unsafe {
                staged.with_ptr(|source| {
                    session.copy_bytes(input_ref.raw_ptr(), source, staged.byte_len(), OP)
                })?;
                session.copy_bytes(output.raw_ptr(), input_ref.raw_ptr(), output.byte_len(), OP)?;
                output.assume_init()?
            };
            let host = session.download_tensor(&output, OP)?;
            Ok(host.as_slice()?.to_vec())
        })
    })
}

fn f64_bytes(values: &[f64]) -> &[u8] {
    // SAFETY: `f64` is plain data; the byte slice borrows `values` for its lifetime.
    unsafe {
        std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), std::mem::size_of_val(values))
    }
}

pub(crate) fn check() -> Result<(), Box<dyn std::error::Error>> {
    // A CPU engine is not a CUDA engine: the window declines, and the kernel keeps its CPU path.
    let mut cpu = tenferro_cpu::CpuEngine::serial();
    let mut caches = ExtensionCacheStore::new();
    let mut plans = HashMap::new();
    {
        let mut context = ExtensionExecutionContext::new(&mut cpu, &mut caches);
        assert!(vendor_copy(&mut context, &mut plans, &[1.0]).is_none());
    }

    if !gpu_available() {
        println!("cuda window: no CUDA device; compile-only check");
        return Ok(());
    }
    let mut engine = CudaEngine::open(CudaDeviceId::from_ordinal(0))?;
    let values = [1.0_f64, -2.5, 4.0];
    for _ in 0..2 {
        let mut context = ExtensionExecutionContext::new(&mut engine, &mut caches);
        let copied = vendor_copy(&mut context, &mut plans, &values)
            .expect("a CUDA engine opens the window")?;
        assert_eq!(copied, values);
    }
    assert_eq!(
        plans.len(),
        1,
        "the runtime identity keys one plan per runtime"
    );
    Ok(())
}
