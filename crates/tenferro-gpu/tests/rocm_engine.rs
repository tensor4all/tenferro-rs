//! The ROCm engine skeleton: device-free contract tests, and the `#[ignore]` device tests
//! that the `rocm-device` profile ran with `TENFERRO_REQUIRE_ROCM=1`.

// Parked with the ROCm engine until the HIP runtime has a registry dependency.
#![cfg(any())]

use tenferro_gpu::rocm::{
    download_tensor, rocm_available, rocm_devices, upload_tensor, RocmDeviceId, RocmEngine,
    RocmEngineError, RocmGfxTarget, RocmRuntime,
};
use tenferro_tensor::{Complex32, Complex64, DeviceKind, GpuBackendKind, MemoryKind, Tensor};

/// The gfx target keeps the ISA and drops the target-feature suffix HIP appends.
#[test]
fn gfx_target_parsing_drops_the_feature_suffix() {
    assert_eq!(RocmGfxTarget::parse("gfx1150").as_str(), "gfx1150");
    assert_eq!(RocmGfxTarget::parse("gfx1150:xnack-").as_str(), "gfx1150");
    assert_eq!(
        RocmGfxTarget::parse("gfx90a:sramecc+:xnack-").as_str(),
        "gfx90a"
    );
    assert!(RocmGfxTarget::parse("gfx90a").is_cdna());
    assert!(!RocmGfxTarget::parse("gfx1151").is_cdna());
}

/// Discovery is idempotent and never fails on a host without ROCm: absent is not broken.
#[test]
fn discovery_is_idempotent() {
    let first = rocm_devices();
    let second = rocm_devices();
    assert_eq!(first.is_ok(), second.is_ok());
    if let (Ok(first), Ok(second)) = (first, second) {
        assert_eq!(first.len(), second.len());
        let ordinals: Vec<u32> = first.iter().map(|d| d.id().ordinal()).collect();
        assert_eq!(ordinals, (0..first.len() as u32).collect::<Vec<_>>());
    }
    assert_eq!(rocm_available(), rocm_available());
}

/// A host without a usable device reports `Unavailable` rather than binding nothing.
#[test]
fn open_without_a_device_is_typed() {
    if rocm_available() {
        return;
    }
    let opened = RocmEngine::open(RocmDeviceId::from_ordinal(0));
    assert!(matches!(
        opened,
        Err(RocmEngineError::Unavailable { .. } | RocmEngineError::Open(_))
    ));
}

/// A host tensor is refused by the download route instead of being moved implicitly.
#[test]
fn download_refuses_a_host_tensor() {
    if !rocm_available() {
        return;
    }
    let runtime = RocmRuntime::new(RocmDeviceId::from_ordinal(0)).expect("a visible device");
    let host = Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0]).unwrap();
    let error = download_tensor(&runtime, &host).expect_err("a host tensor is foreign");
    assert_eq!(error.kind(), tenferro_tensor::ErrorKind::RuntimeState);
}

#[cfg(feature = "rocm")]
fn round_trip<T>(runtime: &RocmRuntime, values: Vec<T>, shape: Vec<usize>)
where
    T: tenferro_tensor::TensorScalar + PartialEq + std::fmt::Debug + Send + Sync + 'static,
{
    let host = Tensor::from_vec_col_major(shape, values.clone()).unwrap();
    let device = upload_tensor(runtime, &host).expect("upload");
    let placement = device.placement();
    assert_eq!(placement.memory_kind, MemoryKind::Device);
    let device_id = placement.device.as_ref().expect("a device placement");
    assert_eq!(device_id.kind, DeviceKind::Gpu(GpuBackendKind::Rocm));
    assert_eq!(device_id.ordinal, runtime.device_ordinal());
    let back = download_tensor(runtime, &device).expect("download");
    assert_eq!(back.dtype(), host.dtype());
    assert_eq!(back.shape(), host.shape());
    assert_eq!(back.as_slice::<T>().unwrap(), values.as_slice());
}

/// Upload and download round-trip every served dtype, placed on the ROCm device.
#[test]
#[ignore = "requires an AMD ROCm device"]
fn transfer_round_trips_every_dtype() {
    let runtime = RocmRuntime::new(RocmDeviceId::from_ordinal(0)).expect("a visible device");
    round_trip(&runtime, vec![1.5_f64, -2.0, 0.25], vec![3]);
    round_trip(&runtime, vec![1.5_f32, -2.0, 0.25], vec![3]);
    round_trip(&runtime, vec![1_i32, -2, 3], vec![3]);
    round_trip(&runtime, vec![1_i64, -2, 3], vec![3]);
    round_trip(
        &runtime,
        vec![Complex32::new(1.0, 0.5), Complex32::new(-2.0, 1.0)],
        vec![2],
    );
    round_trip(
        &runtime,
        vec![Complex64::new(1.0, 0.5), Complex64::new(-2.0, 1.0)],
        vec![2],
    );
    round_trip(&runtime, vec![true, false, true], vec![3]);
}

/// An allocation from one runtime is foreign to another runtime on the same device.
#[test]
#[ignore = "requires an AMD ROCm device"]
fn a_second_runtime_refuses_the_first_runtimes_buffer() {
    let first = RocmRuntime::new(RocmDeviceId::from_ordinal(0)).expect("a visible device");
    let second = RocmRuntime::new(RocmDeviceId::from_ordinal(0)).expect("a visible device");
    let host = Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0]).unwrap();
    let device = upload_tensor(&first, &host).expect("upload");
    let error = download_tensor(&second, &device).expect_err("another runtime's buffer");
    assert_eq!(error.kind(), tenferro_tensor::ErrorKind::RuntimeState);
}

/// The allocation pool is per runtime and freed with it: the counters report live bytes.
#[test]
#[ignore = "requires an AMD ROCm device"]
fn the_pool_accounts_for_live_buffers() {
    let runtime = RocmRuntime::new(RocmDeviceId::from_ordinal(0)).expect("a visible device");
    assert_eq!(runtime.memory_info().expect("pool stats").used_bytes, 0);
    let buffer = runtime.alloc_zeroed(4096).expect("allocation");
    assert!(runtime.memory_info().expect("pool stats").used_bytes >= 4096);
    assert_eq!(
        runtime.download_bytes(&buffer).expect("download").len(),
        4096
    );
    runtime.synchronize().expect("synchronise");
}

/// Opening and closing an engine leaves no operation queued on the stream.
#[test]
#[ignore = "requires an AMD ROCm device"]
fn engine_open_close_is_clean() {
    let engine = RocmEngine::open(RocmDeviceId::from_ordinal(0)).expect("an engine");
    assert_eq!(engine.device().id().ordinal(), 0);
    engine.synchronize().expect("synchronise");
    drop(engine);
}
