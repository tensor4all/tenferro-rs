//! Host-side tests of the descriptor checks, its ownership and the identity table. None of them
//! needs a CUDA device; `tests/seam_dlpack.rs` covers the import itself.

use std::sync::atomic::{AtomicUsize, Ordering};

use super::*;

/// A descriptor whose deleter counts its calls and frees nothing else.
struct Producer {
    shape: Vec<i64>,
    strides: Option<Vec<i64>>,
    deletions: Arc<AtomicUsize>,
}

unsafe extern "C" fn delete(raw: *mut DLManagedTensorVersioned) {
    // SAFETY: `descriptor` leaked both boxes, and the deleter runs once.
    unsafe {
        let managed = Box::from_raw(raw);
        let producer = Box::from_raw(managed.manager_ctx.cast::<Producer>());
        producer.deletions.fetch_add(1, Ordering::SeqCst);
    }
}

/// A valid `f32` descriptor on device 0, adjusted by `edit` before ownership is taken.
fn descriptor(
    shape: &[i64],
    strides: Option<&[i64]>,
    edit: impl FnOnce(&mut DLManagedTensorVersioned),
) -> (DlpackTensor, Arc<AtomicUsize>) {
    let deletions = Arc::new(AtomicUsize::new(0));
    let producer = Box::into_raw(Box::new(Producer {
        shape: shape.to_vec(),
        strides: strides.map(<[i64]>::to_vec),
        deletions: Arc::clone(&deletions),
    }));
    // SAFETY: `producer` was just leaked and is freed by `delete` only.
    let (shape_ptr, strides_ptr) = unsafe {
        let producer = &mut *producer;
        (
            producer.shape.as_mut_ptr(),
            producer
                .strides
                .as_mut()
                .map_or(std::ptr::null_mut(), |strides| strides.as_mut_ptr()),
        )
    };
    let mut managed = DLManagedTensorVersioned {
        version: DLPackVersion {
            major: DLPACK_MAJOR_VERSION,
            minor: DLPACK_MINOR_VERSION,
        },
        manager_ctx: producer.cast(),
        deleter: Some(delete),
        flags: 0,
        dl_tensor: DLTensor {
            data: 0x1000 as *mut c_void,
            device: DLDevice {
                device_type: K_DL_CUDA,
                device_id: 0,
            },
            ndim: i32::try_from(shape.len()).unwrap(),
            dtype: DLDataType {
                code: K_DL_FLOAT,
                bits: 32,
                lanes: 1,
            },
            shape: shape_ptr,
            strides: strides_ptr,
            byte_offset: 0,
        },
    };
    edit(&mut managed);
    // SAFETY: the descriptor is valid, uniquely owned and only described, never read on a device.
    let tensor = unsafe { DlpackTensor::from_raw(Box::into_raw(Box::new(managed))) }.unwrap();
    (tensor, deletions)
}

fn describe(
    shape: &[i64],
    strides: Option<&[i64]>,
    edit: impl FnOnce(&mut DLManagedTensorVersioned),
) -> Result<Description, DlpackImportError> {
    descriptor(shape, strides, edit).0.describe(0)
}

#[test]
fn the_abi_matches_the_dlpack_1_0_header() {
    use std::mem::{offset_of, size_of};
    assert_eq!(size_of::<DLPackVersion>(), 8);
    assert_eq!(size_of::<DLDevice>(), 8);
    assert_eq!(size_of::<DLDataType>(), 4);
    assert_eq!(offset_of!(DLTensor, device), 8);
    assert_eq!(offset_of!(DLTensor, ndim), 16);
    assert_eq!(offset_of!(DLTensor, dtype), 20);
    assert_eq!(offset_of!(DLTensor, shape), 24);
    assert_eq!(offset_of!(DLTensor, strides), 32);
    assert_eq!(offset_of!(DLTensor, byte_offset), 40);
    assert_eq!(size_of::<DLTensor>(), 48);
    assert_eq!(offset_of!(DLManagedTensorVersioned, manager_ctx), 8);
    assert_eq!(offset_of!(DLManagedTensorVersioned, deleter), 16);
    assert_eq!(offset_of!(DLManagedTensorVersioned, flags), 24);
    assert_eq!(offset_of!(DLManagedTensorVersioned, dl_tensor), 32);
    assert_eq!(size_of::<DLManagedTensorVersioned>(), 80);
}

#[test]
fn the_julia_descriptor_is_a_compact_column_major_matrix() {
    let description = describe(&[2, 3], Some(&[1, 2]), |managed| {
        managed.flags = DLPACK_FLAG_BITMASK_READ_ONLY;
    })
    .unwrap();
    assert_eq!(
        description,
        Description {
            dtype: DType::F32,
            shape: vec![2, 3],
            bytes: 24,
            address: 0x1000,
        }
    );
}

#[test]
fn every_supported_dtype_maps_to_its_scalar_and_the_rest_are_refused() {
    let dtype = |code, bits, lanes| dtype_of(DLDataType { code, bits, lanes });
    assert_eq!(dtype(K_DL_FLOAT, 32, 1).unwrap(), (DType::F32, 4));
    assert_eq!(dtype(K_DL_FLOAT, 64, 1).unwrap(), (DType::F64, 8));
    assert_eq!(dtype(K_DL_COMPLEX, 64, 1).unwrap(), (DType::C32, 8));
    assert_eq!(dtype(K_DL_COMPLEX, 128, 1).unwrap(), (DType::C64, 16));
    assert_eq!(dtype(K_DL_INT, 32, 1).unwrap(), (DType::I32, 4));
    assert_eq!(dtype(K_DL_INT, 64, 1).unwrap(), (DType::I64, 8));
    // Half precision, unsigned, bfloat, bool, and a vector of a supported type.
    for (code, bits, lanes) in [
        (K_DL_FLOAT, 16, 1),
        (1, 32, 1),
        (4, 16, 1),
        (6, 8, 1),
        (K_DL_FLOAT, 32, 2),
        (K_DL_FLOAT, 32, 0),
    ] {
        assert!(matches!(
            dtype(code, bits, lanes),
            Err(DlpackImportError::UnsupportedDType { .. })
        ));
    }
}

#[test]
fn only_layouts_that_are_column_major_in_memory_are_accepted() {
    // Null strides mean row-major: fine for a scalar, a vector and a matrix with one long axis.
    for shape in [&[][..], &[5], &[1, 5], &[5, 1, 1], &[1, 1]] {
        assert!(describe(shape, None, |_| {}).is_ok(), "{shape:?}");
    }
    // The stride of an axis of extent one is never used.
    assert!(describe(&[2, 1, 3], Some(&[1, 99, 2]), |_| {}).is_ok());
    assert!(matches!(
        describe(&[2, 3], None, |_| {}),
        Err(DlpackImportError::NonCompactLayout { strides }) if strides.is_empty()
    ));
    for strides in [[3, 1], [1, 4], [2, 4], [-1, 2]] {
        assert!(matches!(
            describe(&[2, 3], Some(&strides), |_| {}),
            Err(DlpackImportError::NonCompactLayout { strides: found }) if found == strides
        ));
    }
}

#[test]
fn an_empty_tensor_needs_no_address_offset_or_strides() {
    let description = describe(&[2, 0], Some(&[7, 7]), |managed| {
        managed.dl_tensor.data = std::ptr::null_mut();
        managed.dl_tensor.byte_offset = 64;
    })
    .unwrap();
    assert_eq!((description.bytes, description.address), (0, 0));
    assert_eq!(description.shape, [2, 0]);
}

#[test]
fn malformed_shapes_are_refused_before_the_device_is_asked() {
    let invalid = |result| matches!(result, Err(DlpackImportError::InvalidShape { .. }));
    assert!(invalid(describe(&[2, -3], Some(&[1, 2]), |_| {})));
    assert!(invalid(describe(&[2], None, |managed| {
        managed.dl_tensor.ndim = -1;
    })));
    assert!(invalid(describe(&[2], None, |managed| {
        managed.dl_tensor.shape = std::ptr::null_mut();
    })));
    // The element count fits, the byte count does not.
    assert!(invalid(describe(&[i64::MAX], None, |_| {})));
    // Strides that overflow although the tensor is empty: the constructor would refuse them.
    assert!(invalid(describe(
        &[1 << 40, 1 << 40, 0],
        Some(&[1, 1, 1]),
        |_| {}
    )));
}

#[test]
fn unsupported_headers_are_refused_with_their_own_reason() {
    assert!(matches!(
        describe(&[2], None, |managed| managed.flags = 1 << 2),
        Err(DlpackImportError::UnsupportedFlags { flags: 4 })
    ));
    assert!(matches!(
        describe(&[2], None, |managed| managed.dl_tensor.device.device_type =
            13),
        Err(DlpackImportError::UnsupportedDevice {
            device_type: 13,
            device_id: 0
        })
    ));
    for ordinal in [1, -1] {
        assert!(matches!(
            describe(&[2], None, |managed| managed
                .dl_tensor
                .device
                .device_id = ordinal),
            Err(DlpackImportError::DeviceMismatch { expected: 0, found }) if found == ordinal
        ));
    }
    assert!(matches!(
        describe(&[2], None, |managed| managed.dl_tensor.byte_offset = 4),
        Err(DlpackImportError::NonZeroByteOffset { byte_offset: 4 })
    ));
}

#[test]
fn another_major_version_is_refused_and_still_deleted() {
    let (tensor, deletions) = descriptor(&[2], None, |managed| {
        managed.version.major = 2;
        // A later ABI may put anything here; it must not be read.
        managed.dl_tensor.shape = std::ptr::dangling_mut();
        managed.dl_tensor.ndim = i32::MAX;
    });
    assert!(matches!(
        tensor.describe(0),
        Err(DlpackImportError::UnsupportedVersion { major: 2, minor: 0 })
    ));
    assert_eq!(deletions.load(Ordering::SeqCst), 0);
    drop(tensor);
    assert_eq!(deletions.load(Ordering::SeqCst), 1);
}

#[test]
fn a_descriptor_without_a_deleter_is_refused_and_can_be_dropped() {
    let (tensor, _) = descriptor(&[2], None, |managed| managed.deleter = None);
    assert!(matches!(
        tensor.describe(0),
        Err(DlpackImportError::MissingDeleter)
    ));
    let raw = tensor.into_raw();
    // SAFETY: `into_raw` returned the only handle to the descriptor `descriptor` built.
    unsafe {
        (*raw).deleter = Some(delete);
        drop(DlpackTensor::from_raw(raw));
    }
}

#[test]
fn the_deleter_runs_once_for_a_drop_and_never_for_into_raw() {
    let (tensor, deletions) = descriptor(&[2], None, |_| {});
    let raw = tensor.into_raw();
    assert_eq!(deletions.load(Ordering::SeqCst), 0);
    // SAFETY: the descriptor was just handed back, unconsumed.
    let owner = Box::new(DlpackOwner(unsafe { DlpackTensor::from_raw(raw) }.unwrap()));
    // The runtime may release an owner on any host thread.
    std::thread::spawn(move || t4a_cuda_runtime::ForeignOwner::release(owner))
        .join()
        .unwrap();
    assert_eq!(deletions.load(Ordering::SeqCst), 1);
}

#[test]
fn a_rejection_names_the_reason_without_dumping_the_descriptor() {
    let (tensor, _) = descriptor(&[2], None, |_| {});
    let rejected = ImportRejected {
        error: DlpackImportError::MissingDeleter,
        tensor,
    };
    assert!(rejected.to_string().contains("no deleter"));
    assert!(std::error::Error::source(&rejected).is_some());
    assert!(!format!("{rejected:?}").contains("0x"));
}

#[test]
fn overlapping_imports_share_an_identity_until_the_allocation_is_released() {
    let next = std::cell::Cell::new(0_u64);
    let fresh = || {
        next.set(next.get() + 1);
        AllocationId::from_backend_id(next.get())
    };
    let mut identities = ForeignIdentities::default();
    let first = Arc::new(());
    let shared = identities.identity(0x1000, &first, fresh);
    assert_eq!(identities.identity(0x1000, &first, fresh), shared);
    assert_ne!(identities.identity(0x2000, &Arc::new(()), fresh), shared);

    // The producer freed the allocation and got the same base back: a new record, a new
    // identity, whether or not somebody (a lease) still holds the old record.
    let second = Arc::new(());
    let reused = identities.identity(0x1000, &second, fresh);
    assert_ne!(reused, shared);
    drop(first);
    drop(second);
    assert_ne!(identities.identity(0x1000, &Arc::new(()), fresh), reused);
}

#[test]
fn dead_identities_do_not_accumulate() {
    let mut identities = ForeignIdentities::default();
    let live = Arc::new(());
    let kept = identities.identity(0, &live, || AllocationId::from_backend_id(1));
    for base in 1..10_000 {
        identities.identity(base, &Arc::new(()), || AllocationId::from_backend_id(2));
    }
    assert!(identities.entries.len() <= MIN_IDENTITY_SWEEP);
    assert_eq!(
        identities.identity(0, &live, || AllocationId::from_backend_id(3)),
        kept
    );
}
