//! The `TENFERRO_CUDA_ALLOCATOR` switch, and the driver backend on a device.

use std::ffi::OsStr;

use super::{choice_from, AllocatorChoice};

#[test]
fn the_old_pool_stays_the_default_and_only_vmm_selects_the_device_allocator() {
    assert_eq!(choice_from(None), AllocatorChoice::Pool);
    for value in ["", "pool", "0", "1", "on", "vmm2", "cuda"] {
        assert_eq!(
            choice_from(Some(OsStr::new(value))),
            AllocatorChoice::Pool,
            "{value:?}"
        );
    }
    for value in ["vmm", "VMM", " vmm\n"] {
        assert_eq!(
            choice_from(Some(OsStr::new(value))),
            AllocatorChoice::Vmm,
            "{value:?}"
        );
    }
    assert!(super::state_for(AllocatorChoice::Pool).is_none());
    assert!(super::state_for(AllocatorChoice::Vmm).is_some());
}

/// A block from the driver backend is writable and readable, and a freed block is handed out
/// again without creating physical memory again.
#[test]
#[ignore = "requires CUDA"]
fn a_device_block_is_usable_and_reused_without_a_new_chunk() {
    use crate::cuda::{gpu_available, CudaDeviceId, CudaRuntime};
    use cudarc::driver::sys;

    assert!(gpu_available(), "CUDA test requires an available device");
    let runtime = CudaRuntime::with_allocator(
        CudaDeviceId::from_ordinal(0),
        t4a_cuda_runtime::Config::default(),
        AllocatorChoice::Vmm,
    )
    .expect("open the runtime with the device allocator");
    assert!(runtime.device_alloc_enabled());
    let bytes = 3 << 20;
    let block = runtime.device_allocate(bytes).expect("allocate");
    let first = runtime
        .device_alloc_stats()
        .expect("the allocator exists now");
    assert!(first.mapped_bytes >= bytes);
    assert_eq!(first.used_bytes, bytes.next_multiple_of(256));
    assert!(first.phys_creates >= 1);
    // One contiguous run of new pages: one set_access.
    assert_eq!(first.set_access_calls, 1);
    let address = block.address();
    let readback = runtime
        .with_current_context("device allocator test", || {
            let mut host = [0u8; 16];
            // SAFETY: the block is mapped and accessible for `bytes`; both calls are
            // synchronous with respect to the host.
            unsafe {
                assert_eq!(
                    sys::cuMemsetD8_v2(address, 0x5a, bytes as usize),
                    sys::CUresult::CUDA_SUCCESS
                );
                assert_eq!(sys::cuCtxSynchronize(), sys::CUresult::CUDA_SUCCESS);
                assert_eq!(
                    sys::cuMemcpyDtoH_v2(host.as_mut_ptr().cast(), address, host.len()),
                    sys::CUresult::CUDA_SUCCESS
                );
            }
            host
        })
        .expect("activate the context");
    assert_eq!(readback, [0x5a; 16]);
    drop(block);
    let again = runtime.device_allocate(bytes).expect("allocate again");
    assert_eq!(again.address(), address);
    let second = runtime.device_alloc_stats().expect("the allocator exists");
    assert_eq!(second.phys_creates, first.phys_creates);
    assert_eq!(second.set_access_calls, first.set_access_calls);
    assert_eq!(second.phys_releases, 0);
}
