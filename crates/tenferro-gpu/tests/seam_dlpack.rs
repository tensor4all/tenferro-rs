#![cfg(feature = "cuda")]

//! DLPack import on a device (tenferro-rs#2815): no copy, no allocation, read-only, one identity
//! per allocation, and a deleter that runs only after the last device read.

use tenferro_gpu::cuda::cudarc::driver::sys;
use tenferro_gpu::cuda::dlpack::*;
use tenferro_gpu::cuda::{
    download_tensor, gpu_available, upload_pending, upload_tensor, CudaDeviceId, CudaEngine,
    PinnedHostBuffer, TransferSubmitError,
};
use tenferro_tensor::{
    ContractionScalar, Engine, ErrorKind, Tensor, TensorElementwise, TensorRead, TensorStructural,
    TensorWrite,
};

#[path = "support/dlpack_producer.rs"]
mod dlpack_producer;
use dlpack_producer::{stall, Producer};

const MATRIX: [f32; 6] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];

fn setup() -> Option<(CudaEngine, Producer)> {
    if !gpu_available() {
        return None;
    }
    let engine = CudaEngine::open(CudaDeviceId::from_ordinal(0)).expect("CUDA engine");
    let producer = Producer::new(engine.runtime());
    Some((engine, producer))
}

fn read_f32(engine: &CudaEngine, tensor: &Tensor) -> Vec<f32> {
    download_tensor(engine.runtime(), tensor)
        .expect("download")
        .as_slice::<f32>()
        .expect("f32")
        .to_vec()
}

fn import(engine: &mut CudaEngine, tensor: DlpackTensor) -> (Tensor, ForeignLease) {
    engine
        .import_dlpack(tensor, ReadyOn::synchronized())
        .expect("import")
}

#[test]
#[ignore = "requires CUDA"]
fn an_import_reads_the_producers_memory_without_a_copy_or_an_allocation() {
    let Some((mut engine, producer)) = setup() else {
        return;
    };
    let address = producer.alloc(&MATRIX);
    let descriptor = producer.describe(address, K_DL_FLOAT, 32, &[2, 3]);

    let before = engine.runtime().stats().expect("stats");
    let uploads = engine.runtime().host_uploads();
    let (tensor, lease) = import(&mut engine, descriptor);
    let after = engine.runtime().stats().expect("stats");
    assert_eq!(after.retirement.allocations, before.retirement.allocations);
    assert_eq!(after.retirement.launches, before.retirement.launches);
    assert_eq!(after.live_bytes, before.live_bytes);
    assert_eq!(after.foreign_live, before.foreign_live + 1);
    assert_eq!(after.foreign_live_bytes, before.foreign_live_bytes + 24);
    assert_eq!(engine.runtime().host_uploads(), uploads);

    let seen = engine
        .with_raw("seam_dlpack", |session| {
            let span = session.tensor(tensor.as_typed::<f32>().expect("f32"))?;
            Ok(span.with_ptr(|pointer| pointer as usize as u64))
        })
        .expect("raw session");
    assert_eq!(seen, address, "the tensor is the producer's memory");
    assert_eq!(tensor.shape(), [2, 3]);
    assert_eq!(read_f32(&engine, &tensor), MATRIX);

    // An owned tensor with the same values gives the same results, bit for bit.
    let host = Tensor::from_vec_col_major(vec![2, 3], MATRIX.to_vec()).expect("host");
    let owned = upload_tensor(engine.runtime(), &host).expect("upload");
    for (imported, owned) in [
        (
            engine.add_read(
                TensorRead::from_tensor(&tensor),
                TensorRead::from_tensor(&owned),
            ),
            engine.add_read(
                TensorRead::from_tensor(&owned),
                TensorRead::from_tensor(&owned),
            ),
        ),
        (
            engine.transpose_read(TensorRead::from_tensor(&tensor), &[1, 0]),
            engine.transpose_read(TensorRead::from_tensor(&owned), &[1, 0]),
        ),
    ] {
        assert_eq!(
            read_f32(&engine, &imported.expect("imported operand")),
            read_f32(&engine, &owned.expect("owned operand"))
        );
    }

    drop(tensor);
    engine.runtime().synchronize().expect("synchronize");
    assert!(lease.released());
    assert_eq!(lease.outstanding(), 0);
    assert_eq!(producer.drain(), [address]);
    producer.free(address);
}

#[test]
#[ignore = "requires CUDA"]
fn overlapping_imports_share_one_identity_and_release_one_by_one() {
    let Some((mut engine, producer)) = setup() else {
        return;
    };
    let values: Vec<f32> = (0..16).map(|value| value as f32).collect();
    let address = producer.alloc(&values);
    let interior = address + 16;
    let whole = producer.describe(address, K_DL_FLOAT, 32, &[16]);
    let part = producer.describe(interior, K_DL_FLOAT, 32, &[4]);
    let (whole, whole_lease) = import(&mut engine, whole);
    let (part, part_lease) = import(&mut engine, part);
    let id = |tensor: &Tensor| {
        tensor
            .as_typed::<f32>()
            .and_then(|typed| typed.backend_buffer())
            .and_then(|buffer| buffer.allocation_id())
            .expect("allocation id")
    };
    assert_eq!(id(&whole), id(&part));
    assert_eq!(read_f32(&engine, &part), [4.0, 5.0, 6.0, 7.0]);

    // In reverse order: the first release must not say the allocation is free.
    drop(part);
    engine.runtime().synchronize().expect("synchronize");
    assert_eq!(producer.drain(), [interior]);
    assert!(part_lease.released() && !whole_lease.released());
    assert_eq!(part_lease.outstanding(), 1);
    assert_eq!(read_f32(&engine, &whole), values);

    let first = id(&whole);
    drop(whole);
    engine.runtime().synchronize().expect("synchronize");
    assert_eq!(producer.drain(), [address]);
    assert_eq!(part_lease.outstanding(), 0);

    // The leases still exist, but a new import of the address is a new borrow.
    let again = producer.describe(address, K_DL_FLOAT, 32, &[16]);
    let (again, _) = import(&mut engine, again);
    assert_ne!(id(&again), first);
    drop(again);
    engine.runtime().synchronize().expect("synchronize");
    producer.free(address);
}

#[test]
#[ignore = "requires CUDA"]
fn the_deleter_waits_for_queued_reads() {
    let Some((mut engine, producer)) = setup() else {
        return;
    };
    let address = producer.alloc(&MATRIX);
    let descriptor = producer.describe(address, K_DL_FLOAT, 32, &[6]);
    let (tensor, lease) = import(&mut engine, descriptor);
    // Compile the kernel first, so that only the stall holds the measured read back.
    let read = |engine: &mut CudaEngine| {
        engine
            .add_read(
                TensorRead::from_tensor(&tensor),
                TensorRead::from_tensor(&tensor),
            )
            .expect("add")
    };
    drop(read(&mut engine));
    engine
        .with_raw("seam_dlpack", |session| {
            // SAFETY: the session's own stream.
            unsafe { stall(session.stream().raw_handle() as usize as sys::CUstream) };
            Ok(())
        })
        .expect("stall");
    let doubled = read(&mut engine);
    drop(tensor);
    // Entering the runtime polls the release queue; the read has not run yet.
    let host = Tensor::from_vec_col_major(vec![1], vec![0.0_f32]).expect("host");
    drop(upload_tensor(engine.runtime(), &host).expect("upload"));
    assert!(!lease.released());
    assert_eq!(lease.outstanding(), 1);
    assert_eq!(producer.drain(), []);

    engine.runtime().synchronize().expect("synchronize");
    assert!(lease.released());
    assert_eq!(producer.drain(), [address]);
    assert_eq!(
        read_f32(&engine, &doubled),
        [2.0, 4.0, 6.0, 8.0, 10.0, 12.0]
    );
    producer.free(address);
}

#[test]
#[ignore = "requires CUDA"]
fn an_import_waits_for_the_producers_stream() {
    let Some((mut engine, producer)) = setup() else {
        return;
    };
    let address = producer.alloc(&[0.0_f32; 4]);
    let stream = producer.in_context(|| {
        let mut stream = std::ptr::null_mut();
        // SAFETY: a new stream of the current context, and a write inside the allocation. The
        // stall makes a reader that does not wait see the zeros.
        unsafe {
            let created = sys::cuStreamCreate(&mut stream, 0);
            assert_eq!(created, sys::CUresult::CUDA_SUCCESS);
            stall(stream);
            let written = sys::cuMemsetD32Async(address, 1.5_f32.to_bits(), 4, stream);
            assert_eq!(written, sys::CUresult::CUDA_SUCCESS);
        }
        stream as usize as u64
    });
    let descriptor = producer.describe(address, K_DL_FLOAT, 32, &[4]);
    // SAFETY: the stream is alive and orders the only write.
    let ready = unsafe { ReadyOn::from_raw_stream(stream) };
    let (tensor, _) = engine.import_dlpack(descriptor, ready).expect("import");
    assert_eq!(read_f32(&engine, &tensor), [1.5; 4]);

    drop(tensor);
    engine.runtime().synchronize().expect("synchronize");
    producer.in_context(|| {
        // SAFETY: the producer's own stream, unused from here on.
        let destroyed = unsafe { sys::cuStreamDestroy_v2(stream as usize as sys::CUstream) };
        assert_eq!(destroyed, sys::CUresult::CUDA_SUCCESS);
    });
    producer.free(address);
}

#[test]
#[ignore = "requires CUDA"]
fn a_refused_import_hands_the_descriptor_back_unconsumed() {
    let Some((mut engine, producer)) = setup() else {
        return;
    };
    let address = producer.alloc(&[0.0_f32; 16]);
    let host = [0.0_f32; 16];
    let before = engine.runtime().stats().expect("stats");
    let mut refuse = |descriptor: DlpackTensor| {
        let rejected = engine
            .import_dlpack(descriptor, ReadyOn::synchronized())
            .expect_err("refused");
        assert_eq!(producer.drain(), [], "the deleter must not have run");
        let raw = rejected.tensor.into_raw();
        // SAFETY: the descriptor was handed back unconsumed.
        drop(unsafe { DlpackTensor::from_raw(raw) });
        assert_eq!(producer.drain().len(), 1);
        rejected.error
    };
    assert!(matches!(
        refuse(producer.describe(address + 48, K_DL_FLOAT, 32, &[1 << 30])),
        DlpackImportError::Runtime(ForeignImportError::OutOfRange { .. })
    ));
    assert!(matches!(
        refuse(producer.describe(address + 4, K_DL_FLOAT, 32, &[2])),
        DlpackImportError::Runtime(ForeignImportError::Misaligned { .. })
    ));
    assert!(matches!(
        refuse(producer.describe(0, K_DL_FLOAT, 32, &[2])),
        DlpackImportError::Runtime(ForeignImportError::NullPointer)
    ));
    assert!(matches!(
        refuse(producer.describe(host.as_ptr() as usize as u64, K_DL_FLOAT, 32, &[2])),
        DlpackImportError::Runtime(
            ForeignImportError::InvalidPointer | ForeignImportError::NotDeviceMemory { .. }
        )
    ));
    assert!(matches!(
        refuse(producer.describe(address, K_DL_FLOAT, 16, &[2])),
        DlpackImportError::UnsupportedDType { .. }
    ));
    let typed = engine
        .import_dlpack_typed::<f64>(
            producer.describe(address, K_DL_FLOAT, 32, &[2]),
            ReadyOn::synchronized(),
        )
        .expect_err("refused");
    assert!(matches!(
        typed.error,
        DlpackImportError::TypedMismatch { .. }
    ));
    drop(typed);

    let after = engine.runtime().stats().expect("stats");
    assert_eq!(after.foreign_live, before.foreign_live);
    assert_eq!(after.retirement.allocations, before.retirement.allocations);
    producer.free(address);
}

#[test]
#[ignore = "requires CUDA"]
fn an_empty_import_is_accepted_and_still_released() {
    let Some((mut engine, producer)) = setup() else {
        return;
    };
    let descriptor = producer.describe(0, K_DL_INT, 64, &[0, 3]);
    let (tensor, lease) = engine
        .import_dlpack_typed::<i64>(descriptor, ReadyOn::synchronized())
        .expect("import");
    assert_eq!(tensor.shape(), [0, 3]);
    drop(tensor);
    engine.runtime().synchronize().expect("synchronize");
    assert!(lease.released());
    assert_eq!(producer.drain(), [0]);
}

#[test]
#[ignore = "requires CUDA"]
fn every_write_path_refuses_an_import_and_leaves_it_unchanged() {
    let Some((mut engine, producer)) = setup() else {
        return;
    };
    let address = producer.alloc(&MATRIX);
    let descriptor = producer.describe(address, K_DL_FLOAT, 32, &[6]);
    let (mut tensor, _) = import(&mut engine, descriptor);
    let host = Tensor::from_vec_col_major(vec![6], vec![9.0_f32; 6]).expect("host");
    let owned = upload_tensor(engine.runtime(), &host).expect("upload");
    let refused = |result: tenferro_tensor::Result<()>| {
        let error = result.expect_err("a write must be refused");
        assert_eq!(error.kind(), ErrorKind::RuntimeState, "{error}");
        assert!(error.to_string().contains("read-only"), "{error}");
    };

    refused(engine.copy_read_into(
        TensorRead::from_tensor(&owned),
        TensorWrite::from_tensor(&mut tensor),
    ));
    refused(engine.add_read_into(
        TensorRead::from_tensor(&owned),
        TensorRead::from_tensor(&owned),
        TensorWrite::from_tensor(&mut tensor),
    ));
    refused(engine.axpby_read_into_accum(
        ContractionScalar::F32(1.0),
        TensorRead::from_tensor(&owned),
        ContractionScalar::F32(1.0),
        TensorWrite::from_tensor(&mut tensor),
    ));
    refused(engine.scale_tensor_write(TensorWrite::from_tensor(&mut tensor), 2.0, "scale"));
    refused(engine.with_raw("seam_dlpack", |session| {
        session
            .tensor_mut(tensor.as_typed::<f32>().expect("f32"))
            .map(drop)
    }));
    refused(engine.with_raw("seam_dlpack", |session| {
        session
            .tensor_write::<f32>(&mut TensorWrite::from_tensor(&mut tensor), "seam_dlpack")
            .map(drop)
    }));
    let source = PinnedHostBuffer::new(engine.runtime(), 24).expect("pinned");
    let Err(TransferSubmitError::Rejected(rejected)) =
        upload_pending(engine.runtime(), source, tensor)
    else {
        panic!("an upload into an import must be refused");
    };
    assert_eq!(read_f32(&engine, &rejected.value), MATRIX);
    assert_eq!(producer.read::<f32>(address, 6), MATRIX);
    drop(rejected);
    engine.runtime().synchronize().expect("synchronize");
    producer.free(address);
}
