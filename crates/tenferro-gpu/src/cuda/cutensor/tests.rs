//! The plan-cache bound (#2777) and the per-call contraction workspace on a device (#2998).

use super::{plan_cache_bound, LARGE_DEVICE_BYTES, MAX_CACHED_PLANS, SMALL_DEVICE_CACHED_PLANS};

const GIB: u64 = 1 << 30;

#[test]
fn a_large_device_caches_128_plans_and_a_small_one_32() {
    assert_eq!(MAX_CACHED_PLANS, 128);
    assert_eq!(SMALL_DEVICE_CACHED_PLANS, 32);
    for gib in [64_u64, 80, 141] {
        assert_eq!(plan_cache_bound(gib * GIB), 128, "{gib} GiB");
    }
    for gib in [8_u64, 16, 24, 40, 48, 63] {
        assert_eq!(plan_cache_bound(gib * GIB), 32, "{gib} GiB");
    }
    assert_eq!(plan_cache_bound(LARGE_DEVICE_BYTES - 1), 32);
    // An unknown size takes the small bound.
    assert_eq!(plan_cache_bound(0), 32);
}

#[test]
fn buffer_free_contraction_descriptor_validates_and_hashes_without_output_buffer() {
    use super::{
        signature_of, validate_contraction_operands, ContractionDescriptor, OperandLayout,
    };
    use t4a_cuda_kernels::DType;

    let a = OperandLayout {
        modes: &[0, 2],
        extents: &[16, 8],
        strides: &[1, 16],
    };
    let b = OperandLayout {
        modes: &[2, 1],
        extents: &[8, 32],
        strides: &[1, 8],
    };
    let d = OperandLayout {
        modes: &[0, 1],
        extents: &[16, 32],
        strides: &[1, 16],
    };
    let overwrite = ContractionDescriptor {
        dtype: DType::C32,
        a,
        b,
        c: None,
        d,
        conj_a: false,
        conj_b: true,
    };
    assert!(validate_contraction_operands(&overwrite).is_ok());

    let accum_on_d = ContractionDescriptor {
        c: Some(d),
        ..overwrite
    };
    assert!(validate_contraction_operands(&accum_on_d).is_ok());
    // Presence of an explicit C descriptor distinguishes the plan key from an overwrite.
    assert_ne!(signature_of(&overwrite), signature_of(&accum_on_d));

    // A mismatched operand layout is refused before any device buffer or workspace is touched.
    let bad = ContractionDescriptor {
        d: OperandLayout {
            modes: &[0, 1],
            extents: &[16],
            strides: &[1, 16],
        },
        ..overwrite
    };
    assert!(validate_contraction_operands(&bad).is_err());
}

/// The handle takes the bound of the device it was opened on (#2777).
#[test]
#[ignore = "requires CUDA"]
fn a_handle_takes_the_bound_of_its_device() {
    use crate::cuda::{gpu_available, CudaDeviceId, CudaEngine};

    assert!(gpu_available(), "CUDA test requires an available device");
    let engine = CudaEngine::open(CudaDeviceId::from_ordinal(0)).expect("open CUDA engine");
    let runtime = engine.runtime().clone();
    let cutensor = super::Cutensor::new(&runtime).expect("cuTENSOR");
    assert_eq!(
        cutensor.max_cached_plans(),
        plan_cache_bound(runtime.device_info().total_memory_bytes())
    );
}

/// A device runtime for the workspace tests.
fn device_runtime() -> (crate::cuda::CudaEngine, crate::cuda::CudaRuntime) {
    use crate::cuda::{gpu_available, CudaDeviceId, CudaEngine};

    assert!(gpu_available(), "CUDA test requires an available device");
    let engine = CudaEngine::open(CudaDeviceId::from_ordinal(0)).expect("open CUDA engine");
    let runtime = engine.runtime().clone();
    (engine, runtime)
}

/// Contract the column-major `(m, k) x (k, n)` product of `a = i % 5` and `b = j % 3 - 1` on
/// `cutensor`, and check it against the host.
fn contract_a_product(
    runtime: &crate::cuda::CudaRuntime,
    cutensor: &mut super::Cutensor,
    (m, n, k): (usize, usize, usize),
) {
    use super::{Contraction, Operand};
    use t4a_cuda_kernels::DType;

    let a: Vec<f64> = (0..m * k).map(|index| (index % 5) as f64).collect();
    let b: Vec<f64> = (0..k * n).map(|index| (index % 3) as f64 - 1.0).collect();
    let to_bytes = |values: &[f64]| -> Vec<u8> {
        values
            .iter()
            .flat_map(|value| value.to_ne_bytes())
            .collect()
    };
    let a_buf = runtime.upload_bytes(&to_bytes(&a)).expect("upload a");
    let b_buf = runtime.upload_bytes(&to_bytes(&b)).expect("upload b");
    let d_buf = runtime
        .upload_bytes(&to_bytes(&vec![0.0; m * n]))
        .expect("upload d");
    cutensor
        .contract(&Contraction {
            dtype: DType::F64,
            a: Operand {
                buffer: &a_buf,
                modes: &[0, 2],
                extents: &[m as i64, k as i64],
                strides: &[1, m as i64],
            },
            b: Operand {
                buffer: &b_buf,
                modes: &[2, 1],
                extents: &[k as i64, n as i64],
                strides: &[1, k as i64],
            },
            c: None,
            d: Operand {
                buffer: &d_buf,
                modes: &[0, 1],
                extents: &[m as i64, n as i64],
                strides: &[1, m as i64],
            },
            alpha: (1.0, 0.0),
            beta: (0.0, 0.0),
            conj_a: false,
            conj_b: false,
        })
        .expect("contract");
    let observed: Vec<f64> = runtime
        .download_bytes(&d_buf)
        .expect("download d")
        .as_chunks::<8>()
        .0
        .iter()
        .map(|word| f64::from_ne_bytes(*word))
        .collect();
    let mut expected = vec![0.0; m * n];
    for column in 0..n {
        for row in 0..m {
            expected[row + column * m] = (0..k)
                .map(|inner| a[row + inner * m] * b[inner + column * k])
                .sum();
        }
    }
    // Small integers: the products and sums are exact in f64.
    assert_eq!(observed, expected);
}

/// A contraction borrows its workspace for the call and gives it back: after the stream has
/// passed it, the runtime holds exactly the bytes it held before, and the next call with the
/// same plan borrows again and computes the same exact product (#2998).
#[test]
#[ignore = "requires CUDA"]
fn a_contraction_gives_its_workspace_back_to_the_pool_after_the_call() {
    let (_engine, runtime) = device_runtime();
    let mut cutensor = super::Cutensor::new(&runtime).expect("cuTENSOR");
    let shape = (64, 48, 32);
    // The cold call plans; the warm call reuses the plan and borrows a fresh workspace.
    contract_a_product(&runtime, &mut cutensor, shape);
    runtime
        .synchronize()
        .expect("synchronize after the cold call");
    let live_after_cold = runtime.stats().expect("runtime stats").live_bytes;
    contract_a_product(&runtime, &mut cutensor, shape);
    runtime
        .synchronize()
        .expect("synchronize after the warm call");
    assert_eq!(cutensor.cold_plans(), 1);
    assert_eq!(cutensor.warm_hits(), 1);
    // The operands of both calls were dropped, and the handle keeps no workspace, so nothing
    // the calls borrowed is still live.
    assert_eq!(
        runtime.stats().expect("runtime stats").live_bytes,
        live_after_cold
    );
    let before_drop = runtime.stats().expect("runtime stats").live_bytes;
    drop(cutensor);
    runtime.synchronize().expect("synchronize after the handle");
    // Dropping the handle frees no device workspace: there is none left to free.
    assert_eq!(
        runtime.stats().expect("runtime stats").live_bytes,
        before_drop
    );
}

/// With `TENFERRO_CUDA_ALLOCATOR=vmm` both tensor operands and contraction workspaces come from
/// `t4a_cuda_runtime::CachingAllocator`: the product is exact, `pool_id == 0`, and the warm call
/// reuses the cold call's mapped pages without creating physical memory again (#3030).
#[test]
#[ignore = "requires CUDA"]
fn with_the_caching_allocator_tensors_and_workspaces_share_it_and_are_reused() {
    use crate::cuda::{gpu_available, CudaDeviceId, CudaRuntime};

    assert!(gpu_available(), "CUDA test requires an available device");
    let runtime = CudaRuntime::with_allocator(
        CudaDeviceId::from_ordinal(0),
        t4a_cuda_runtime::Config::default(),
        crate::cuda::vmm::AllocatorChoice::Vmm,
    )
    .expect("open runtime with caching allocator for cuTENSOR contraction");
    assert_eq!(runtime.stats().expect("runtime stats").pool_id, 0);
    let mut cutensor = super::Cutensor::new(&runtime).expect("cuTENSOR handle for vmm test");
    let shape = (256, 192, 128);
    contract_a_product(&runtime, &mut cutensor, shape);
    runtime
        .synchronize()
        .expect("synchronize after the cold vmm contraction");
    let cold = runtime
        .caching_allocator_stats()
        .expect("caching allocator stats after cold contraction");
    assert_eq!(
        cold.allocated_bytes, 0,
        "operands and workspace went back after the cold call"
    );
    assert!(cold.reserved_bytes > 0);
    assert!(cold.num_device_alloc >= 1);
    let live = runtime.stats().expect("runtime stats").live_bytes;
    contract_a_product(&runtime, &mut cutensor, shape);
    runtime
        .synchronize()
        .expect("synchronize after the warm vmm contraction");
    let warm = runtime
        .caching_allocator_stats()
        .expect("caching allocator stats after warm contraction");
    assert_eq!(warm.num_device_alloc, cold.num_device_alloc);
    assert_eq!(warm.num_device_free, 0);
    assert_eq!(warm.allocated_bytes, 0);
    assert_eq!(runtime.stats().expect("runtime stats").live_bytes, live);
}

/// With the recommendation refused, the plan is created with the library's minimum, the
/// fallback is recorded under its condition, and the contraction is still exact (#2998).
#[test]
#[ignore = "requires CUDA"]
fn without_a_recommendation_the_plan_takes_the_minimum_and_records_why() {
    let (_engine, runtime) = device_runtime();
    let mut cutensor = super::Cutensor::new(&runtime).expect("cuTENSOR");
    super::arm_no_recommendation();
    contract_a_product(&runtime, &mut cutensor, (40, 24, 16));
    let log = cutensor.workspace_fallbacks();
    assert_eq!(log.no_recommendation, 1);
    assert_eq!(log.recommendation_exceeds_available, 0);
    assert_eq!(
        log.last,
        Some(super::workspace::Fallback::NoRecommendation {
            detail: "injected: no recommendation".to_owned()
        })
    );
    // The arm was used once: the next shape plans from its recommendation again.
    contract_a_product(&runtime, &mut cutensor, (8, 8, 8));
    assert_eq!(cutensor.workspace_fallbacks().no_recommendation, 1);
}

/// A small contraction's recommendation fits the device, so no plan falls back (#2998).
#[test]
#[ignore = "requires CUDA"]
fn with_a_recommendation_that_fits_no_plan_falls_back() {
    let (_engine, runtime) = device_runtime();
    let mut cutensor = super::Cutensor::new(&runtime).expect("cuTENSOR");
    for shape in [(4, 3, 2), (32, 16, 8), (64, 48, 32)] {
        contract_a_product(&runtime, &mut cutensor, shape);
    }
    assert_eq!(cutensor.cold_plans(), 3);
    assert_eq!(
        *cutensor.workspace_fallbacks(),
        super::workspace::FallbackLog::default()
    );
}

/// A fresh handle has borrowed no contraction workspace yet (#2998).
#[test]
#[ignore = "requires CUDA"]
fn a_fresh_handle_reports_zero_workspace_bytes() {
    let (_engine, runtime) = device_runtime();
    let cutensor = super::Cutensor::new(&runtime).expect("cuTENSOR");
    assert_eq!(cutensor.workspace_bytes(), 0);
}
