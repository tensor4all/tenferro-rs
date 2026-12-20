#![cfg(feature = "cuda")]

//! Compact same-runtime CUDA leaves and residuals are retained without a copy (#2815 phase 0).
//!
//! The eager leaf and staged-input paths used to materialize every CUDA tensor through
//! `to_contiguous_read`, copying each input into fresh pool memory on every step. A compact
//! same-domain tensor now moves into the retained container as it is, and a compact residual
//! view is staged by borrowing it. This test pins the boundary with the runtime's allocation
//! counter and the eager materialization counters rather than timing.
//!
//! Run with: `cargo test -p tenferro-ad --features cuda --test integration
//! gpu_eager_leaf_residual_retention -- --ignored`

use tenferro_ad::{eager_materialization_counts, EagerRuntime};
use tenferro_gpu::cuda::{download_tensor, gpu_available, upload_tensor, CudaDeviceId, CudaEngine};
use tenferro_runtime::{ExecutionEngine, Tensor, TypedTensor};
use tenferro_tensor::TensorRead;

fn f64_vector(len: usize, value: impl Fn(usize) -> f64) -> Tensor {
    Tensor::from_typed::<f64>(
        TypedTensor::from_vec_col_major(vec![len], (0..len).map(value).collect())
            .expect("host vector"),
    )
}

#[test]
#[ignore = "requires a CUDA device"]
fn compact_cuda_leaves_and_residuals_are_retained_without_materialization() {
    assert!(gpu_available(), "CUDA test requires an available device");
    let mut gpu = CudaEngine::open(CudaDeviceId::from_ordinal(0)).expect("open CUDA engine");
    let ctx = EagerRuntime::new().expect("eager runtime");
    let host = f64_vector(32, |index| (index % 13) as f64 * 0.25 + 0.5);
    let uploaded_for_leaf = upload_tensor(gpu.runtime(), &host).expect("upload leaf");

    let allocations_before = gpu.runtime().stats().expect("stats").retirement.allocations;
    let materializations_before = eager_materialization_counts();
    let x = {
        let engine: &mut dyn ExecutionEngine = &mut gpu;
        ctx.with_eager_session(&mut *engine, |session| {
            session.variable_from(uploaded_for_leaf)
        })
        .expect("variable leaf")
    };
    let allocations_after = gpu.runtime().stats().expect("stats").retirement.allocations;
    assert_eq!(
        allocations_after - allocations_before,
        0,
        "importing a compact same-runtime CUDA leaf must allocate no device memory"
    );
    assert_eq!(
        eager_materialization_counts().since(materializations_before),
        tenferro_ad::EagerMaterializationCounts::zero(),
        "importing a compact same-runtime CUDA leaf must not materialize through the engine"
    );
    assert!(
        matches!(x.tensor_read(), TensorRead::View(_)),
        "a compact same-runtime CUDA leaf must still read as a descriptor view"
    );

    // A backward pass stages the saved residual and the unit seed from the same runtime.
    let loss = ctx
        .with_eager_session(&mut gpu, |session| {
            let square = session.mul(&x, &x)?;
            session.reduce_sum(&square, Some(&[0]))
        })
        .expect("loss");
    let backward_materializations_before = eager_materialization_counts();
    ctx.with_eager_session(&mut gpu, |session| session.backward(&loss))
        .expect("backward");
    let backward_materializations =
        eager_materialization_counts().since(backward_materializations_before);
    assert_eq!(
        backward_materializations.to_contiguous_read,
        (0, 0),
        "a compact same-runtime residual must be borrowed, not materialized"
    );

    let gradient = x.grad().expect("grad slot").expect("gradient");
    let gradient = {
        let engine: &mut dyn ExecutionEngine = &mut gpu;
        gradient.to_tensor(&mut *engine).expect("gradient tensor")
    };
    let downloaded = download_tensor(gpu.runtime(), &gradient).expect("download");
    let expected: Vec<f64> = host
        .as_slice::<f64>()
        .expect("host")
        .iter()
        .map(|value| 2.0 * value)
        .collect();
    assert_eq!(
        downloaded.as_slice::<f64>().expect("gradient"),
        &expected[..]
    );
}
