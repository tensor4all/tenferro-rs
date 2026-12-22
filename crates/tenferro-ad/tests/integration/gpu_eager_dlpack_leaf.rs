#![cfg(feature = "cuda")]

//! An imported DLPack allocation is an eager leaf like any other device tensor (#2815): no copy at
//! leaf creation or backward, the same gradient as an owned leaf, and the producer's memory stays
//! borrowed until the graph and its queued reads are gone.
//!
//! Run with: `cargo test -p tenferro-ad --features cuda --test integration
//! gpu_eager_dlpack_leaf -- --ignored`

use tenferro_ad::{
    eager_materialization_counts, EagerMaterializationCounts, EagerRuntime, EagerTensor,
};
use tenferro_gpu::cuda::dlpack::{ReadyOn, K_DL_FLOAT};
use tenferro_gpu::cuda::{download_tensor, gpu_available, upload_tensor, CudaDeviceId, CudaEngine};
use tenferro_runtime::{ExecutionEngine, Tensor};

#[path = "../../../tenferro-gpu/tests/support/dlpack_producer.rs"]
mod dlpack_producer;
use dlpack_producer::Producer;

/// `x` as a tracked leaf, the gradient of `sum(x * x)` with respect to it, and the eager
/// materializations of leaf creation and backward. Reading the gradient back copies it, so the
/// counters are read before that.
fn squared_sum_gradient(
    gpu: &mut CudaEngine,
    ctx: &std::sync::Arc<EagerRuntime>,
    x: Tensor,
) -> (EagerTensor, Vec<f64>, EagerMaterializationCounts) {
    let before = eager_materialization_counts();
    let x = ctx
        .with_eager_session(&mut *gpu, |session| session.variable_from(x))
        .expect("leaf");
    ctx.with_eager_session(&mut *gpu, |session| {
        let square = session.mul(&x, &x)?;
        let loss = session.reduce_sum(&square, Some(&[0, 1]))?;
        session.backward(&loss)
    })
    .expect("backward");
    let materializations = eager_materialization_counts().since(before);
    let gradient = x.grad().expect("grad slot").expect("gradient");
    let gradient = gradient
        .to_tensor(&mut *gpu as &mut dyn ExecutionEngine)
        .expect("gradient tensor");
    let host = download_tensor(gpu.runtime(), &gradient).expect("download");
    let gradient = host.as_slice::<f64>().expect("f64").to_vec();
    (x, gradient, materializations)
}

#[test]
#[ignore = "requires a CUDA device"]
fn an_imported_leaf_goes_through_backward_without_a_copy_and_is_released_after_it() {
    assert!(gpu_available(), "CUDA test requires an available device");
    let mut gpu = CudaEngine::open(CudaDeviceId::from_ordinal(0)).expect("open CUDA engine");
    let producer = Producer::new(gpu.runtime());
    let values = [0.5_f64, 1.0, 1.5, 2.0, 2.5, 3.0];

    let host = Tensor::from_vec_col_major(vec![2, 3], values.to_vec()).expect("host");
    let owned = upload_tensor(gpu.runtime(), &host).expect("upload");
    let owned_ctx = EagerRuntime::new().expect("eager runtime");
    let (_, expected, _) = squared_sum_gradient(&mut gpu, &owned_ctx, owned);

    let address = producer.alloc(&values);
    let descriptor = producer.describe(address, K_DL_FLOAT, 64, &[2, 3]);
    let ctx = EagerRuntime::new().expect("eager runtime");
    let uploads = gpu.runtime().host_uploads();
    let allocations = gpu.runtime().stats().expect("stats").retirement.allocations;
    let (imported, lease) = gpu
        .import_dlpack(descriptor, ReadyOn::synchronized())
        .expect("import");
    let probe = ctx
        .with_eager_session(&mut gpu, |session| session.constant_from(imported))
        .expect("constant leaf");
    assert_eq!(
        gpu.runtime().stats().expect("stats").retirement.allocations,
        allocations,
        "import and leaf creation must allocate no device memory"
    );
    assert_eq!(gpu.runtime().host_uploads(), uploads);
    drop(probe);

    let descriptor = producer.describe(address, K_DL_FLOAT, 64, &[2, 3]);
    let (imported, leaf_lease) = gpu
        .import_dlpack(descriptor, ReadyOn::synchronized())
        .expect("import");
    let (leaf, gradient, materializations) = squared_sum_gradient(&mut gpu, &ctx, imported);
    assert_eq!(
        materializations.to_contiguous_read,
        (0, 0),
        "neither the leaf nor its residual may be copied"
    );
    assert_eq!(gradient, expected);
    assert_eq!(producer.read::<f64>(address, 6), values);

    let settle = |gpu: &mut CudaEngine| {
        ExecutionEngine::synchronize(gpu).expect("retire the runs");
        gpu.runtime().synchronize().expect("synchronize");
    };
    // The leaf still reads the memory, whatever has been synchronized.
    settle(&mut gpu);
    assert!(!leaf_lease.released());
    assert!(leaf_lease.outstanding() > 0);

    drop(leaf);
    drop(ctx);
    settle(&mut gpu);
    assert!(lease.released() && leaf_lease.released());
    assert_eq!(leaf_lease.outstanding(), 0);
    assert_eq!(producer.drain(), [address, address]);
    producer.free(address);
}
