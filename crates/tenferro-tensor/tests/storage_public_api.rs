use std::any::Any;
use std::fs;
use std::path::PathBuf;

use tenferro_tensor::{
    BackendStorage, BackendStorageHandle, HostAccessError, HostReadGuard, HostWriteGuard, Rank,
    StorageBuffer, Tensor, TensorRead, TensorView, TypedTensor,
};

fn source(path: &str) -> String {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    fs::read_to_string(root.join(path)).expect("source contract file")
}

/// `src/types.rs` plus every file below `src/types/`, in sorted order.
fn type_sources() -> String {
    fn collect(dir: &std::path::Path, out: &mut Vec<PathBuf>) {
        let mut entries: Vec<PathBuf> = fs::read_dir(dir)
            .expect("types source directory")
            .map(|entry| entry.expect("directory entry").path())
            .collect();
        entries.sort();
        for path in entries {
            if path.is_dir() {
                collect(&path, out);
            } else if path.extension().is_some_and(|ext| ext == "rs") {
                out.push(path);
            }
        }
    }

    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let mut files = vec![root.join("src/types.rs")];
    collect(&root.join("src/types"), &mut files);
    files
        .iter()
        .map(|path| fs::read_to_string(path).expect("source contract file"))
        .collect::<Vec<_>>()
        .join("\n")
}

#[test]
fn canonical_owner_view_and_mutable_view_surface_is_available() {
    let mut owner =
        TypedTensor::<f64, Rank<2>>::from_vec_col_major([2, 2], vec![1.0; 4]).expect("owner");
    {
        let view = owner.as_view();
        assert_eq!(view.shape(), &[2, 2]);
        assert_eq!(view.strides(), &[1, 2]);
        let duplicate = view.duplicate().expect("view duplicate");
        assert_eq!(duplicate.as_slice().expect("duplicate data"), &[1.0; 4]);
    }
    {
        let mut view = owner.as_view_mut();
        assert_eq!(view.shape(), &[2, 2]);
        view.get_mut(&[1, 0])
            .expect("mutable element")
            .clone_from(&3.0);
        let duplicate = view.duplicate().expect("mutable view duplicate");
        assert_eq!(
            duplicate.as_slice().expect("duplicate data"),
            &[1.0, 3.0, 1.0, 1.0]
        );
    }
    let owner = Tensor::from_typed::<f64>(
        TypedTensor::<f64>::from_vec_col_major(vec![2, 2], vec![1.0; 4]).expect("dynamic owner"),
    );
    let read = TensorRead::from_tensor(&owner);
    assert_eq!(read.shape(), &[2, 2]);
}

#[test]
fn dtype_erased_views_have_explicit_duplicate_boundaries() {
    let tensor = Tensor::from_vec_col_major([2], vec![2.0_f64, 4.0]).expect("tensor");
    let view = TensorView::F64(
        tensor
            .as_typed::<f64>()
            .expect("constructed an f64 tensor")
            .as_view(),
    );
    let duplicate = view.duplicate().expect("duplicate");
    assert_eq!(duplicate.as_slice::<f64>().expect("data"), &[2.0, 4.0]);
}

#[test]
fn provider_exports_and_transfer_defaults_are_normalized() {
    let gpu_lib = source("../tenferro-gpu/src/lib.rs");
    assert!(gpu_lib.contains("pub mod cuda"));
    assert!(!gpu_lib.contains("pub mod cuda_interop"));
    assert!(!gpu_lib.contains("pub use cubecl::{"));

    let backend = source("src/backend.rs");
    let transfer = &backend[backend
        .find("pub trait TensorDeviceTransfer")
        .expect("transfer trait")..];
    assert!(!transfer.contains("tensor.duplicate()"));
    assert!(transfer.contains("TensorRead<'_>"));

    let types = type_sources();
    // The runtime-union tensor must stay non-`Clone`: cloning it could silently
    // deep-copy or regroup a backend owner. Only the statically host-owned
    // representation implements `Clone` (D1/D4).
    assert!(!types.contains("impl<T, R: TensorRank> Clone for TypedTensor<T, R> {"));
    assert!(!types.contains("impl<T: TensorScalar, R: TensorRank> Clone for TypedTensor<T, R> {"));
    assert!(
        types.contains("impl<T: Clone, R: TensorRank> Clone for TypedTensor<T, R, Host> {"),
        "the statically host-owned representation must offer an explicit host copy"
    );
    assert!(!types.contains("pub struct ArcTensor"));
}

#[derive(Debug)]
struct MinimalBackendStorage(usize);

impl BackendStorage<f64> for MinimalBackendStorage {
    fn backend_family(&self) -> &'static str {
        "minimal-test"
    }

    fn len(&self) -> usize {
        self.0
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

#[test]
fn memory_guards_storage_buffer_and_backend_defaults_contract() {
    let read_guard = HostReadGuard::new(vec![1_i32, 2, 3]);
    assert_eq!(&*read_guard, &[1, 2, 3]);
    assert!(format!("{read_guard:?}").contains("HostReadGuard"));

    let mut written = Vec::new();
    let mut write_guard = HostWriteGuard::new(2, |src: &[i32]| {
        written.extend_from_slice(src);
        Ok(())
    });
    assert_eq!(write_guard.len(), 2);
    assert!(!write_guard.is_empty());
    assert!(format!("{write_guard:?}").contains("HostWriteGuard"));
    assert_eq!(
        write_guard.copy_from_slice(&[10]),
        Err(HostAccessError::LengthMismatch {
            expected: 2,
            actual: 1,
        })
    );
    write_guard.copy_from_slice(&[10, 20]).unwrap();
    drop(write_guard);
    assert_eq!(written, [10, 20]);

    let empty_write = HostWriteGuard::new(0, |_src: &[i32]| Ok(()));
    assert!(empty_write.is_empty());

    let mut minimal = MinimalBackendStorage(0);
    assert!(minimal.is_empty());
    assert!(!minimal.is_read_only());
    assert_eq!(minimal.allocation_domain(), None);
    assert_eq!(minimal.allocation_id(), None);
    assert_eq!(
        minimal.map_read().unwrap_err(),
        HostAccessError::Unsupported {
            backend: "minimal-test",
        }
    );
    assert_eq!(
        minimal.map_write().unwrap_err(),
        HostAccessError::Unsupported {
            backend: "minimal-test",
        }
    );
    assert_eq!(
        minimal.shared_host_slice().unwrap_err(),
        HostAccessError::Unsupported {
            backend: "minimal-test",
        }
    );

    let host_buf = StorageBuffer::Host(vec![1.0_f64, 2.0].into());
    assert_eq!(host_buf.len(), 2);
    assert!(!host_buf.is_empty());
    assert!(!host_buf.is_backend());
    assert!(format!("{host_buf:?}").contains("Host"));

    let backend_buf: StorageBuffer<f64> =
        StorageBuffer::Backend(Box::new(BackendStorageHandle::<f64>::new_with_len(7, 3)));
    assert_eq!(backend_buf.len(), 3);
    assert!(!backend_buf.is_empty());
    assert!(backend_buf.is_backend());
    assert!(format!("{backend_buf:?}").contains("Backend"));
}
