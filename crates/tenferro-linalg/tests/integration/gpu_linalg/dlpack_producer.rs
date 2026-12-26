//! A minimal DLPack producer for the read-only CUDA destination test: it owns a raw CUDA
//! allocation and hands tenferro a read-only descriptor of it.

use std::ffi::c_void;
use std::sync::mpsc::{channel, Receiver, Sender};

use tenferro_gpu::cuda::cudarc::driver::sys;
use tenferro_gpu::cuda::dlpack::*;
use tenferro_gpu::cuda::CudaRuntime;

const OK: sys::CUresult = sys::CUresult::CUDA_SUCCESS;

pub struct Producer {
    runtime: CudaRuntime,
    notify: Sender<u64>,
    notified: Receiver<u64>,
}

struct Keepalive {
    address: u64,
    shape: Vec<i64>,
    strides: Vec<i64>,
    notify: Sender<u64>,
}

unsafe extern "C" fn queue_notification(raw: *mut DLManagedTensorVersioned) {
    // SAFETY: `Producer::describe` leaked both boxes, and the deleter runs once.
    let keepalive = unsafe {
        let managed = Box::from_raw(raw);
        Box::from_raw(managed.manager_ctx.cast::<Keepalive>())
    };
    let _ = keepalive.notify.send(keepalive.address);
}

impl Producer {
    pub fn new(runtime: &CudaRuntime) -> Self {
        let (notify, notified) = channel();
        Self {
            runtime: runtime.clone(),
            notify,
            notified,
        }
    }

    fn in_context<R>(&self, f: impl FnOnce() -> R) -> R {
        self.runtime
            .with_current_context("dlpack producer", f)
            .expect("primary context")
    }

    pub fn alloc<T: Copy>(&self, values: &[T]) -> u64 {
        let bytes = std::mem::size_of_val(values);
        self.in_context(|| {
            let mut address = 0;
            // SAFETY: a fresh allocation of `bytes` bytes, filled from a slice of that length.
            unsafe {
                assert_eq!(sys::cuMemAlloc_v2(&mut address, bytes), OK);
                assert_eq!(
                    sys::cuMemcpyHtoD_v2(address, values.as_ptr().cast(), bytes),
                    OK
                );
            }
            address
        })
    }

    pub fn free(&self, address: u64) {
        // SAFETY: `address` came from `alloc` and no descriptor uses it any more.
        self.in_context(|| assert_eq!(unsafe { sys::cuMemFree_v2(address) }, OK));
    }

    pub fn describe(&self, address: u64, code: u8, bits: u8, shape: &[i64]) -> DlpackTensor {
        let strides = shape
            .iter()
            .scan(1, |stride, extent| {
                let current = *stride;
                *stride *= extent;
                Some(current)
            })
            .collect();
        let mut keepalive = Box::new(Keepalive {
            address,
            shape: shape.to_vec(),
            strides,
            notify: self.notify.clone(),
        });
        let dl_tensor = DLTensor {
            data: address as usize as *mut c_void,
            device: DLDevice {
                device_type: K_DL_CUDA,
                device_id: i32::try_from(self.runtime.device_ordinal()).unwrap(),
            },
            ndim: i32::try_from(shape.len()).unwrap(),
            dtype: DLDataType {
                code,
                bits,
                lanes: 1,
            },
            shape: keepalive.shape.as_mut_ptr(),
            strides: keepalive.strides.as_mut_ptr(),
            byte_offset: 0,
        };
        let managed = Box::new(DLManagedTensorVersioned {
            version: DLPackVersion {
                major: DLPACK_MAJOR_VERSION,
                minor: DLPACK_MINOR_VERSION,
            },
            manager_ctx: Box::into_raw(keepalive).cast(),
            deleter: Some(queue_notification),
            flags: DLPACK_FLAG_BITMASK_READ_ONLY,
            dl_tensor,
        });
        // SAFETY: the descriptor is valid and uniquely owned, and the test keeps its memory
        // alive and unwritten until the notification arrives.
        unsafe { DlpackTensor::from_raw(Box::into_raw(managed)) }.expect("descriptor")
    }

    pub fn drain(&self) -> Vec<u64> {
        self.notified.try_iter().collect()
    }
}
