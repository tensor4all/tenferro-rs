//! Tensor storage over the pool and over the device allocator (#3030).
//!
//! The host test pins the span check a device block's rebased address goes through. The device
//! tests (`#[ignore = "requires CUDA"]`, the `gpu` lane) pin where storage comes from under each
//! allocator, that a block's bytes survive every transfer path, that the two allocators give the
//! same results, and that a block is freed without the runtime's submission lock.

use super::check_span;

#[test]
fn a_span_is_accepted_up_to_the_end_and_refused_past_it() {
    assert!(check_span(64, 0, 64).is_ok());
    assert!(check_span(64, 64, 0).is_ok());
    assert!(check_span(64, 8, 56).is_ok());
    assert!(check_span(0, 0, 0).is_ok());
    for (len, offset, required) in [(64, 0, 65), (64, 8, 57), (64, 65, 0), (0, 0, 1)] {
        match check_span(len, offset, required) {
            Err(t4a_cuda_runtime::Error::OutOfRange {
                len: l,
                offset: o,
                required: r,
            }) => assert_eq!((l, o, r), (len, offset, required)),
            other => panic!("{len} {offset} {required}: {other:?}"),
        }
    }
    // The end overflows: refused, not wrapped around.
    assert!(check_span(64, usize::MAX, 2).is_err());
}

mod device {
    use tenferro_tensor::{Tensor, TensorDot, TensorRead};

    use super::super::CudaBuffer;
    use crate::cuda::vmm::AllocatorChoice;
    use crate::cuda::{
        download_tensor, gpu_available, upload_tensor, CudaDeviceId, CudaEngine, CudaRuntime,
    };

    fn runtime(choice: AllocatorChoice) -> CudaRuntime {
        assert!(gpu_available(), "CUDA test requires an available device");
        CudaRuntime::with_allocator(
            CudaDeviceId::from_ordinal(0),
            t4a_cuda_runtime::Config::default(),
            choice,
        )
        .expect("open the runtime")
    }

    fn storage(tensor: &Tensor) -> &CudaBuffer {
        crate::cuda::pending::cuda_storage(tensor)
            .expect("a CUDA tensor")
            .allocation()
    }

    /// Small integers, so every product and sum below is exact in `f64`.
    fn values(len: usize, modulus: usize) -> Vec<f64> {
        (0..len).map(|i| (i % modulus) as f64 - 2.0).collect()
    }

    fn used_bytes(runtime: &CudaRuntime) -> u64 {
        runtime
            .device_alloc_stats()
            .map_or(0, |stats| stats.used_bytes)
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn with_the_device_allocator_tensor_storage_is_a_block_and_round_trips() {
        let runtime = runtime(AllocatorChoice::Vmm);
        let data = values(3 * 1024 + 5, 7);
        let host = Tensor::from_vec_col_major(vec![data.len()], data.clone()).expect("host");
        let device = upload_tensor(&runtime, &host).expect("upload");
        assert!(matches!(storage(&device), CudaBuffer::Device(_)));
        let used = used_bytes(&runtime);
        assert!(used >= (data.len() * 8) as u64);
        let back = download_tensor(&runtime, &device).expect("download");
        assert_eq!(back.as_slice::<f64>().expect("f64"), data.as_slice());
        // A zero-filled allocation reads back as zeros, from a block that may reuse freed bytes.
        drop(device);
        runtime.synchronize().expect("synchronize");
        assert_eq!(
            used_bytes(&runtime),
            0,
            "the dropped tensor's block went back"
        );
        let zeros = crate::cuda::structural::alloc_tensor(
            &runtime,
            tenferro_tensor::DType::F64,
            &[data.len()],
        )
        .expect("zeroed");
        assert!(matches!(storage(&zeros), CudaBuffer::Device(_)));
        let back = download_tensor(&runtime, &zeros).expect("download");
        assert!(back
            .as_slice::<f64>()
            .expect("f64")
            .iter()
            .all(|v| *v == 0.0));
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn with_the_old_pool_tensor_storage_stays_in_the_pool() {
        let runtime = runtime(AllocatorChoice::Pool);
        let host = Tensor::from_vec_col_major(vec![16], values(16, 5)).expect("host");
        let device = upload_tensor(&runtime, &host).expect("upload");
        assert!(matches!(storage(&device), CudaBuffer::Pool(_)));
        assert!(runtime.device_alloc_stats().is_none());
    }

    /// The same contraction on an engine of each allocator gives the same exact values, and the
    /// block-backed output is a device block.
    #[test]
    #[ignore = "requires CUDA"]
    fn a_contraction_gives_the_same_values_under_both_allocators() {
        let (m, n, k) = (33usize, 17usize, 29usize);
        let a = values(m * k, 5);
        let b = values(k * n, 3);
        let mut results = Vec::new();
        for choice in [AllocatorChoice::Pool, AllocatorChoice::Vmm] {
            let mut engine = CudaEngine::over(runtime(choice));
            let upload = |shape: Vec<usize>, data: &[f64]| {
                let host = Tensor::from_vec_col_major(shape, data.to_vec()).expect("host");
                upload_tensor(engine.runtime(), &host).expect("upload")
            };
            let (lhs, rhs) = (upload(vec![m, k], &a), upload(vec![k, n], &b));
            let config = tenferro_tensor::DotGeneralConfig {
                lhs_contracting_dims: [1].into_iter().collect(),
                rhs_contracting_dims: [0].into_iter().collect(),
                lhs_batch_dims: Default::default(),
                rhs_batch_dims: Default::default(),
            };
            let product = engine
                .dot_general_read(
                    TensorRead::from_tensor(&lhs),
                    TensorRead::from_tensor(&rhs),
                    &config,
                )
                .expect("dot_general");
            assert_eq!(
                matches!(storage(&product), CudaBuffer::Device(_)),
                choice == AllocatorChoice::Vmm
            );
            let back = download_tensor(engine.runtime(), &product).expect("download");
            results.push(back.as_slice::<f64>().expect("f64").to_vec());
        }
        assert_eq!(results[0], results[1]);
    }

    /// A block is freed under the allocator's own lock: dropping a tensor inside a raw scope,
    /// which holds the runtime's submission lock, neither deadlocks nor leaks the block.
    #[test]
    #[ignore = "requires CUDA"]
    fn a_block_dropped_inside_a_raw_scope_is_freed() {
        let runtime = runtime(AllocatorChoice::Vmm);
        let buffer = runtime.alloc_storage_zeroed(1 << 20).expect("allocate");
        assert!(matches!(buffer, CudaBuffer::Device(_)));
        assert!(used_bytes(&runtime) >= 1 << 20);
        // SAFETY: the closure enqueues nothing.
        unsafe { runtime.with_raw_locked(Vec::new(), move |_raw| drop(buffer)) }
            .expect("raw scope");
        assert_eq!(used_bytes(&runtime), 0);
    }

    /// A block-backed tensor copies to another runtime through a pool view, bytes intact.
    #[test]
    #[ignore = "requires CUDA"]
    fn a_block_backed_tensor_copies_to_another_runtime() {
        let source = runtime(AllocatorChoice::Vmm);
        let destination = runtime(AllocatorChoice::Pool);
        let data = values(1000, 11);
        let host = Tensor::from_vec_col_major(vec![10, 100], data.clone()).expect("host");
        let device = upload_tensor(&source, &host).expect("upload");
        assert!(matches!(storage(&device), CudaBuffer::Device(_)));
        let copied = source.copy_to(&destination, &device).expect("copy");
        assert_eq!(copied.shape(), &[10, 100]);
        let back = download_tensor(&destination, &copied).expect("download");
        assert_eq!(back.as_slice::<f64>().expect("f64"), data.as_slice());
    }
}
