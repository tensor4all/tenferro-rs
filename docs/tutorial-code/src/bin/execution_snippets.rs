//! Compiled documentation snippets for issue #1609.

// INVARIANT: Independent documentation examples intentionally leave some imports,
// variables, and helper mains unused when compiled as one family binary.
#![allow(dead_code, unused_imports, unused_variables, unused_mut)]

#[rustfmt::skip]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    snippet_parallelism_and_caching_1()?;

    // snippet source: docs/guides/parallelism-and-caching.md:27
    fn snippet_parallelism_and_caching_1() -> Result<(), Box<dyn std::error::Error>> {
        // snippet-start:parallelism_and_caching_1
use tenferro_cpu::{Pool, CpuEngine};

let pool = Pool::builder().threads(4).build()?;
let engine = CpuEngine::new(pool);
assert_eq!(engine.num_threads(), 4);
        // snippet-end:parallelism_and_caching_1
        Ok(())
    }

    snippet_parallelism_and_caching_2()?;

    // snippet source: docs/guides/parallelism-and-caching.md:92
    fn snippet_parallelism_and_caching_2() -> Result<(), Box<dyn std::error::Error>> {
        // snippet-start:parallelism_and_caching_2
use tenferro_cpu::{Pool, CpuEngine};
use tenferro_tensor::{TensorStructural, TypedTensor};

let tensor = TypedTensor::<f64>::from_vec_col_major(
    vec![2, 3],
    vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
)?;
let transposed = tensor.as_view().transpose_view([1, 0])?.into_tensor_read()?;
let mut engine = CpuEngine::new(Pool::builder().threads(4).build()?);
let compact = engine.to_contiguous_read(transposed)?;

assert_eq!(compact.shape(), &[3, 2]);
assert_eq!(compact.as_slice::<f64>()?, &[1.0, 3.0, 5.0, 2.0, 4.0, 6.0]);
        // snippet-end:parallelism_and_caching_2
        Ok(())
    }

    snippet_parallelism_and_caching_3()?;

    // snippet source: docs/guides/parallelism-and-caching.md:166
    fn snippet_parallelism_and_caching_3() -> Result<(), Box<dyn std::error::Error>> {
        // snippet-start:parallelism_and_caching_3
use tenferro_cpu::CpuEngine;

// One serial engine per task of an outer loop that already runs on your pool:
// it never enters a pool, so it cannot oversubscribe the outer one.
let engine = CpuEngine::serial();
assert_eq!(engine.num_threads(), 1);
        // snippet-end:parallelism_and_caching_3
        Ok(())
    }

    snippet_parallelism_and_caching_4()?;

    // snippet source: docs/guides/parallelism-and-caching.md:194
    fn snippet_parallelism_and_caching_4() -> Result<(), Box<dyn std::error::Error>> {
        // snippet-start:parallelism_and_caching_4
use tenferro_cpu::{Pool, CpuEngine};
use tenferro_runtime::{GraphCompiler, Runtime};

let mut compiler = GraphCompiler::new();
let engine = CpuEngine::new(Pool::builder().threads(4).build()?);
let mut builder = Runtime::builder();
builder.register_engine(tenferro_cpu::runtime_engine_registration(&engine)?)?;
let runtime = builder.build()?;
        // snippet-end:parallelism_and_caching_4
        Ok(())
    }

    snippet_parallelism_and_caching_5()?;

    // snippet source: docs/guides/parallelism-and-caching.md:215
    fn snippet_parallelism_and_caching_5() -> Result<(), Box<dyn std::error::Error>> {
        // snippet-start:parallelism_and_caching_5
use std::num::NonZeroUsize;
use tenferro_cpu::CpuEngine;
use tenferro_runtime::ExtensionCacheLimits;

let mut engine = CpuEngine::serial();
let limits = ExtensionCacheLimits::new(
    NonZeroUsize::new(128).ok_or("positive cache-entry limit")?,
)
.with_max_retained_bytes(
    NonZeroUsize::new(64 * 1024 * 1024).ok_or("positive cache-byte limit")?,
);
engine.set_extension_cache_limits(limits);
assert_eq!(engine.extension_cache_limits(), limits);
        // snippet-end:parallelism_and_caching_5
        Ok(())
    }

    snippet_parallelism_and_caching_6()?;

    // snippet source: docs/guides/parallelism-and-caching.md:246
    fn snippet_parallelism_and_caching_6() -> Result<(), Box<dyn std::error::Error>> {
        // snippet-start:parallelism_and_caching_6
use tenferro_cpu::CpuEngine;

let mut engine = CpuEngine::serial();
engine.set_buffer_pool_limit_bytes(32 * 1024 * 1024);
        // snippet-end:parallelism_and_caching_6
        Ok(())
    }

    snippet_parallelism_and_caching_7()?;

    // snippet source: docs/guides/parallelism-and-caching.md:259
    fn snippet_parallelism_and_caching_7() -> Result<(), Box<dyn std::error::Error>> {
        // snippet-start:parallelism_and_caching_7
use tenferro_ad::EagerRuntime;
use tenferro_runtime::{GraphCompiler, Runtime};

fn main() -> Result<(), Box<dyn std::error::Error>> {
let eager = EagerRuntime::new()?;
let runtime = Runtime::builder().build()?;
let mut compiler = GraphCompiler::new();

runtime.clear_prepared_cache()?;
runtime.clear_caches()?;
compiler.clear_caches();
eager.clear_caches()?;
Ok(())
}
main()?;
        // snippet-end:parallelism_and_caching_7
        Ok(())
    }

    snippet_parallelism_and_caching_8()?;

    // snippet source: docs/guides/parallelism-and-caching.md:279
    fn snippet_parallelism_and_caching_8() -> Result<(), Box<dyn std::error::Error>> {
        // snippet-start:parallelism_and_caching_8
use tenferro_cpu::CpuEngine;

let mut engine = CpuEngine::serial();
engine.reset_buffer_pool();
        // snippet-end:parallelism_and_caching_8
        Ok(())
    }

    snippet_parallelism_and_caching_9()?;

    // snippet source: docs/guides/parallelism-and-caching.md
    fn snippet_parallelism_and_caching_9() -> Result<(), Box<dyn std::error::Error>> {
        // snippet-start:parallelism_and_caching_9
use num_complex::Complex64;
use tenferro_cpu::CpuEngine;
use tenferro_runtime::CoreOps;
use tenferro_tensor::{
    Dest, DotGeneralConfig, DotGeneralOptions, TypedTensorView, TypedTensorViewMut,
};

let mut cpu = CpuEngine::serial();
cpu.set_buffer_pool_limit_bytes(1 << 20);
let cfg = DotGeneralConfig {
    lhs_contracting_dims: [1].as_slice().into(),
    rhs_contracting_dims: [1].as_slice().into(),
    lhs_batch_dims: Default::default(),
    rhs_batch_dims: Default::default(),
};

// A large complex contraction leaves a 1 MiB buffer in the pool when dropped.
let a = vec![Complex64::new(1.0, 0.0); 256 * 2];
let x = TypedTensorView::from_col_major(&[256, 2], &a)?;
drop(x.dot_general(&x, cfg.clone(), &mut cpu)?);
let retained_before = cpu.buffer_pool_cache_stats().retained_bytes;

// Write the small result into caller-owned memory so no pool buffer leaves.
let b = vec![1_f64; 64 * 2];
let y = TypedTensorView::from_col_major(&[64, 2], &b)?;
let mut out = vec![0_f64; 64 * 64];
let small = TypedTensorViewMut::from_col_major(&[64, 64], &mut out)?;
y.dot_general_into(
    &y,
    cfg.clone(),
    &DotGeneralOptions::default(),
    &mut cpu,
    Dest::overwrite(small),
)?;
assert!(out.iter().all(|&v| v == 2.0));
assert_eq!(out.capacity(), out.len());
assert_eq!(cpu.buffer_pool_cache_stats().retained_bytes, retained_before);

// The next large contraction reuses the buffer that stayed in the pool.
let hits_before = cpu.buffer_pool_cache_stats().hits;
drop(x.dot_general(&x, cfg, &mut cpu)?);
let after = cpu.buffer_pool_cache_stats();
assert_eq!(after.hits - hits_before, 1);
assert_eq!(after.retained_bytes, retained_before);
        // snippet-end:parallelism_and_caching_9
        Ok(())
    }

    snippet_choosing_a_backend_engine_id()?;

    // snippet source: docs/guides/choosing-a-backend.md (custom engine id)
    fn snippet_choosing_a_backend_engine_id() -> Result<(), Box<dyn std::error::Error>> {
        // snippet-start:choosing_a_backend_engine_id
use tenferro_cpu::{runtime_engine_registration_with_id, Pool, CpuEngine};
use tenferro_runtime::{EngineId, ExecutionEngine, Runtime};

// A caller-chosen engine id must agree on both sides: extension modules are
// installed against the id the runtime registered.
let engine_id = EngineId::new("example.cpu.primary.v1")?;
let engine = CpuEngine::new(Pool::builder().threads(1).build()?)
    .with_runtime_engine_id(engine_id.clone());

let mut builder = Runtime::builder();
builder.register_engine(runtime_engine_registration_with_id(&engine, engine_id)?)?;
let runtime = builder.build()?;
assert_eq!(runtime.snapshot()?.engine_count(), 1);
        // snippet-end:choosing_a_backend_engine_id
        Ok(())
    }

    snippet_troubleshooting_9()?;

    // snippet source: docs/guides/troubleshooting.md:37
    fn snippet_troubleshooting_9() -> Result<(), Box<dyn std::error::Error>> {
        // snippet-start:troubleshooting_9
use tenferro_gpu::cuda::{cuda_devices, gpu_available, upload_tensor, CudaEngine};
use tenferro_tensor::Tensor;

if !gpu_available() {
    return Ok(());
}
let devices = cuda_devices()?;
let device = devices.first().ok_or("no CUDA device is visible")?;
let engine = CudaEngine::open(device.id())?;
let x = Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0])?;
let gpu_x = upload_tensor(engine.runtime(), &x)?;
assert_eq!(gpu_x.shape(), &[2]);
        // snippet-end:troubleshooting_9
        Ok(())
    }

    snippet_troubleshooting_10()?;

    snippet_troubleshooting_11()?;

    // snippet source: docs/guides/troubleshooting.md:87
    fn snippet_troubleshooting_11() -> Result<(), Box<dyn std::error::Error>> {
        // snippet-start:troubleshooting_11
use tenferro_cpu::CpuEngine;
use tenferro_tensor::{TensorStructural, TypedTensor};

let source = TypedTensor::<f64>::from_vec_col_major(
    vec![2, 3],
    vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
)?;
let transposed = source.as_view().transpose_view([1, 0])?;
let error = transposed.as_slice().unwrap_err();
assert!(error
    .to_string()
    .contains("view is not slice-contiguous"));

let mut engine = CpuEngine::serial();
let read = transposed.into_tensor_read()?;
let compact = engine.to_contiguous_read(read)?;
assert_eq!(compact.as_slice::<f64>()?, &[1.0, 3.0, 5.0, 2.0, 4.0, 6.0]);
        // snippet-end:troubleshooting_11
        Ok(())
    }

    snippet_troubleshooting_12()?;

    // snippet source: docs/guides/troubleshooting.md:114
    fn snippet_troubleshooting_12() -> Result<(), Box<dyn std::error::Error>> {
        // snippet-start:troubleshooting_12
use tenferro_tensor::{TypedTensor, TypedTensorViewMut};

let mut data = [1.0_f64, 2.0];
let error = TypedTensorViewMut::from_slice(vec![2], vec![0], 0, &mut data).unwrap_err();
assert!(error
    .to_string()
    .contains("mutable tensor layout may overlap physical elements"));

let mut owner = TypedTensor::<f64>::from_vec_col_major(vec![2], vec![1.0, 2.0])?;
{
    let mut view = owner.as_view_mut();
    *view.get_mut(&[0]).ok_or("index in contiguous owner")? = 3.0;
}
assert_eq!(owner.as_slice()?, &[3.0, 2.0]);
        // snippet-end:troubleshooting_12
        Ok(())
    }

    // snippet source: docs/guides/troubleshooting.md:54
    fn snippet_troubleshooting_10() -> Result<(), Box<dyn std::error::Error>> {
        // snippet-start:troubleshooting_10
use tenferro_gpu::cuda::{cuda_devices, download_tensor, gpu_available, upload_tensor, CudaEngine};
use tenferro_tensor::Tensor;

if !gpu_available() {
    return Ok(());
}
let devices = cuda_devices()?;
let device = devices.first().ok_or("no CUDA device is visible")?;
let engine = CudaEngine::open(device.id())?;
let x = Tensor::from_vec_col_major(vec![1], vec![3.0_f64])?;
let gpu_x = upload_tensor(engine.runtime(), &x)?;
let cpu_x = download_tensor(engine.runtime(), &gpu_x)?;
assert_eq!(cpu_x.as_slice::<f64>()?, &[3.0]);
        // snippet-end:troubleshooting_10
        Ok(())
    }





    Ok(())
}
