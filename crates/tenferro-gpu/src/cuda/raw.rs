//! The owner-scoped raw session an extension crate runs its vendor calls in.
//!
//! The session exposes exactly what a vendor library needs — the runtime's stream, device
//! addresses, and scratch — and nothing that would re-enter the runtime's admission: transfers run
//! on the runtime before the scope opens, because their admission is the lock the scope holds.
//!
//! A caller's tensor is safe to borrow for as long as the vendor work runs: dropping a buffer
//! releases it with `cuMemFreeAsync` on the same stream, so the free is ordered after any call the
//! session enqueued. `retain_tensor` therefore only proves the tensor belongs to this runtime.
//!
//! # The public GPU window
//!
//! This module is the supported way for an extension crate to call a vendor library (cuFFT,
//! cuBLAS, cuSOLVER, ...) on a [`CudaEngine`]'s stream:
//!
//! - [`with_cuda_engine`] recognizes a CUDA engine behind `&mut dyn Engine`;
//! - [`CudaEngine::with_raw`](super::CudaEngine::with_raw) opens a [`Session`];
//! - [`Session::stream`] is the stream every vendor call must be enqueued on;
//! - [`Session::tensor`] / [`Session::tensor_mut`] give the device pointers of the extension's
//!   inputs and outputs, [`Session::tensor_write`] gives the span of a caller's borrowed
//!   destination (an owned tensor or a compact view), [`Session::alloc_output`] /
//!   [`Session::alloc_bytes`] give zero-filled outputs and scratch, and
//!   [`Session::alloc_output_uninit`] / [`Session::alloc_bytes_uninit`] give uninitialized outputs (wrapped in [`UninitOutput`]) and scratch without `cuMemsetD8Async`;
//! - [`CudaEngine::runtime_identity`](super::CudaEngine::runtime_identity) returns a
//!   [`CudaRuntimeIdentity`](super::CudaRuntimeIdentity): `Clone + Eq + Hash` identity equal
//!   only for the same opened runtime, usable as part of a plan-cache key.
//!
//! Explicit-device rules still hold: a tensor that is not resident on this engine is refused
//! (`RuntimeState`), never transferred implicitly, and nothing here synchronizes unless the
//! caller calls [`Session::synchronize`].
//!
//! ```no_run
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! use tenferro_gpu::cuda::{gpu_available, CudaDeviceId, CudaEngine};
//!
//! if gpu_available() {
//!     let mut engine = CudaEngine::open(CudaDeviceId::from_ordinal(0))?;
//!     let key = engine.runtime_identity();
//!     engine.with_raw("example", |session| {
//!         let _stream = session.stream().raw_handle(); // bind a vendor plan to this
//!         let scratch = session.alloc_bytes(1024, "example")?;
//!         assert_eq!(scratch.byte_len(), 1024);
//!         Ok(())
//!     })?;
//!     assert!(key == engine.runtime_identity());
//! }
//! # Ok(())
//! # }
//! ```

use tenferro_tensor::{StorageBuffer, TensorScalar, TensorWrite, TypedTensor};

use super::engine::CudaEngine;
pub use super::foreign_module::{ModuleHandle, ModuleOptions};
use super::storage::CudaStorage;
mod uninit;
pub use uninit::UninitOutput;

/// A handle to the runtime's own stream, valid for the session's life.
#[derive(Debug, Clone, Copy)]
pub struct StreamRef {
    handle: u64,
}

impl StreamRef {
    /// The raw `CUstream`, as the value a vendor binding takes.
    #[must_use]
    pub fn raw_handle(self) -> u64 {
        self.handle
    }
}

/// A device address the session handed out, valid until the scope's work completes.
#[derive(Debug, Clone, Copy)]
pub struct DeviceBytes<'s> {
    pointer: u64,
    bytes: usize,
    _session: std::marker::PhantomData<&'s ()>,
}

impl DeviceBytes<'_> {
    /// Run `f` with the device address.
    pub fn with_ptr<R>(&self, f: impl FnOnce(*mut std::ffi::c_void) -> R) -> R {
        f(self.pointer as usize as *mut std::ffi::c_void)
    }

    /// Number of bytes at the address.
    #[must_use]
    pub fn byte_len(&self) -> usize {
        self.bytes
    }
}

/// A read-only device view of a caller's tensor.
#[derive(Debug, Clone, Copy)]
pub struct TensorRef<'a, T> {
    pointer: u64,
    bytes: usize,
    _tensor: std::marker::PhantomData<&'a T>,
}

impl<T> TensorRef<'_, T> {
    /// The tensor's device address, as a vendor binding takes it.
    pub fn raw_ptr(&self) -> *mut std::ffi::c_void {
        self.pointer as usize as *mut std::ffi::c_void
    }

    /// Run `f` with the tensor's device address.
    pub fn with_ptr<R>(&self, f: impl FnOnce(*mut std::ffi::c_void) -> R) -> R {
        f(self.pointer as usize as *mut std::ffi::c_void)
    }

    /// Number of bytes the tensor spans.
    #[must_use]
    pub fn byte_len(&self) -> usize {
        self.bytes
    }
}

/// A writable device view of a caller's tensor.
#[derive(Debug, Clone, Copy)]
pub struct TensorMut<'a, T> {
    pointer: u64,
    bytes: usize,
    _tensor: std::marker::PhantomData<&'a mut T>,
}

impl<T> TensorMut<'_, T> {
    /// The tensor's device address, as a vendor binding takes it.
    pub fn raw_ptr(&self) -> *mut std::ffi::c_void {
        self.pointer as usize as *mut std::ffi::c_void
    }

    /// Run `f` with the tensor's device address.
    pub fn with_ptr<R>(&self, f: impl FnOnce(*mut std::ffi::c_void) -> R) -> R {
        f(self.pointer as usize as *mut std::ffi::c_void)
    }

    /// Number of bytes the tensor spans.
    #[must_use]
    pub fn byte_len(&self) -> usize {
        self.bytes
    }
}

/// Validate `shape` for a compact column-major tensor of `T` and return its byte length.
fn checked_output_bytes<T: TensorScalar>(
    shape: &[usize],
    op: &'static str,
) -> crate::Result<usize> {
    let count = shape.iter().try_fold(1usize, |product, &extent| {
        product
            .checked_mul(extent)
            .ok_or_else(|| crate::Error::runtime_state(op, "the element count overflows usize"))
    })?;
    let bytes = count
        .checked_mul(std::mem::size_of::<T>().max(1))
        .ok_or_else(|| crate::Error::runtime_state(op, "the byte length overflows usize"))?;
    tenferro_tensor::TensorLayout::<tenferro_tensor::DynRank>::compact(
        tenferro_tensor::ShapeVec::from(shape),
    )
    .map_err(|error| crate::Error::runtime_state(op, error.to_string()))?;
    Ok(bytes)
}

/// One raw scope, handed to an extension's closure.
pub struct Session<'s> {
    runtime: super::CudaRuntime,
    scope: t4a_cuda_runtime::RawScope<'s>,
    /// The engine's vendor resources: a handle is created once per engine and reused by every
    /// later session. The cell is per session and the session is thread-bound, so a shared borrow
    /// during a vendor call costs nothing and keeps `resource` callable while the session is read.
    caches: &'s std::cell::RefCell<tenferro_runtime::ExtensionCacheStore>,
    /// How many resources this engine created rather than reused, for the regression test that
    /// pins their lifetime to the engine.
    resource_inits: &'s std::cell::Cell<u64>,
}

impl<'s> Session<'s> {
    /// The runtime's stream, for a vendor library to bind its plan to.
    #[must_use]
    pub fn stream(&self) -> StreamRef {
        StreamRef {
            handle: self.scope.stream(),
        }
    }

    /// Zero-filled scratch in this runtime's domain.
    ///
    /// The scratch is device memory: it is kept alive as a scope keepalive and frees in this
    /// runtime's stream order, so it charges nothing against the runtime's pending host byte
    /// budget (`Config::pending_host_budget`). Its size is bounded by the device's free memory,
    /// while the retained keepalive still counts against the runtime's
    /// `Config::max_pending_records` cap (1024 by default).
    ///
    /// # Errors
    ///
    /// [`crate::Error::OutOfMemory`] (kind `ErrorKind::OutOfMemory`) when the device pool cannot
    /// satisfy the request.
    /// [`crate::Error::RuntimeStateSource`] when the zero fill fails.
    pub fn alloc_bytes(&self, nbytes: usize, op: &'static str) -> crate::Result<DeviceBytes<'s>> {
        let buffer = self
            .scope
            .alloc_zeroed(nbytes, 256)
            .map_err(|error| crate::cuda::error::runtime_source(op, error))?;
        let pointer = self
            .scope
            .register(&buffer)
            .map_err(|error| crate::cuda::error::runtime_source(op, error))?;
        // The allocation lives as long as this handle: it moves into the scope's keepalives so the
        // device address stays valid until the scope's completion, whatever the caller does.
        //
        // It is retained with `0` bytes because dropping a device buffer releases it with
        // `cuMemFreeAsync` on this runtime's stream (see module docs), so it holds no host lease.
        // `RawScope::retain` adds the retained byte count to the retirement tracker's pending-bytes
        // counter (`RetirementStats::pending_bytes`), which `capacity_fits` checks against
        // `Config::pending_host_budget`; charging `nbytes` here is what once refused every vendor
        // workspace above 256 MiB with `Backpressure` (#3093).
        self.scope
            .retain(Box::new(buffer), 0)
            .map_err(|error| crate::cuda::error::runtime_source(op, error))?;
        Ok(DeviceBytes {
            pointer,
            bytes: nbytes,
            _session: std::marker::PhantomData,
        })
    }

    /// Uninitialized scratch in this runtime's domain, without enqueuing `cuMemsetD8Async`.
    ///
    /// The returned [`DeviceBytes`] exposes only the raw device pointer and byte length; any work
    /// on this session's stream must write bytes before reading them. The allocation stays alive
    /// until the scope's work retires and frees in stream order, just like [`Session::alloc_bytes`].
    ///
    /// # Errors
    ///
    /// [`crate::Error::OutOfMemory`] (kind `ErrorKind::OutOfMemory`) when the device pool cannot
    /// satisfy the request.
    /// [`crate::Error::RuntimeStateSource`] when scope registration or keepalive retention fails.
    ///
    /// # Examples
    ///
    /// ```
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// use tenferro_gpu::cuda::{gpu_available, CudaDeviceId, CudaEngine};
    ///
    /// if gpu_available() {
    ///     let mut engine = CudaEngine::open(CudaDeviceId::from_ordinal(0))?;
    ///     engine.with_raw("alloc_bytes_uninit_example", |session| {
    ///         let scratch = session.alloc_bytes_uninit(1024, "alloc_bytes_uninit_example")?;
    ///         assert_eq!(scratch.byte_len(), 1024);
    ///         Ok(())
    ///     })?;
    /// }
    /// # Ok(())
    /// # }
    /// ```
    pub fn alloc_bytes_uninit(
        &self,
        nbytes: usize,
        op: &'static str,
    ) -> crate::Result<DeviceBytes<'s>> {
        let buffer = self
            .scope
            .alloc_uninit(nbytes, 256)
            .map_err(|error| crate::cuda::error::runtime_source(op, error))?;
        let pointer = self
            .scope
            .register_uninit(&buffer)
            .map_err(|error| crate::cuda::error::runtime_source(op, error))?;
        // The allocation lives as long as this handle: it moves into the scope's keepalives so the
        // device address stays valid until the scope's completion, whatever the caller does, and it
        // adds `0` bytes to `RetirementStats::pending_bytes` for the reason `Session::alloc_bytes`
        // gives.
        self.scope
            .retain(Box::new(buffer), 0)
            .map_err(|error| crate::cuda::error::runtime_source(op, error))?;
        Ok(DeviceBytes {
            pointer,
            bytes: nbytes,
            _session: std::marker::PhantomData,
        })
    }

    /// Copy `bytes` between two device addresses on this session's stream.
    ///
    /// # Errors
    ///
    /// [`crate::Error::RuntimeState`] when the driver refuses the copy.
    /// # Safety
    ///
    /// `destination` and `source` must be device addresses this session's engine owns, `bytes`
    /// must not exceed either allocation, and the ranges must not overlap unless
    /// `cuMemcpyDtoDAsync` allows it. The copy is enqueued on this session's stream, so the
    /// allocations must outlive the point where that work retires.
    pub unsafe fn copy_bytes(
        &self,
        destination: *mut std::ffi::c_void,
        source: *const std::ffi::c_void,
        bytes: usize,
        op: &'static str,
    ) -> crate::Result<()> {
        let status = unsafe {
            cudarc::driver::sys::cuMemcpyDtoDAsync_v2(
                destination as usize as cudarc::driver::sys::CUdeviceptr,
                source as usize as cudarc::driver::sys::CUdeviceptr,
                bytes,
                self.scope.stream() as usize as *mut cudarc::driver::sys::CUstream_st,
            )
        };
        if status != cudarc::driver::sys::CUresult::CUDA_SUCCESS {
            return Err(crate::Error::runtime_state(
                op,
                format!("cuMemcpyDtoDAsync failed with {status:?}"),
            ));
        }
        Ok(())
    }

    /// Copy host `bytes` into fresh scratch of this runtime, on this session's stream.
    ///
    /// The host source is pageable and the copy is asynchronous, so the bytes are moved into the
    /// scope's keepalives: the driver may still be reading them when the caller returns.
    ///
    /// # Errors
    ///
    /// [`crate::Error::OutOfMemory`] (kind `ErrorKind::OutOfMemory`) when the device pool cannot
    /// satisfy the request.
    /// [`crate::Error::RuntimeState`] or [`crate::Error::RuntimeStateSource`] when the copy is
    /// refused.
    pub fn upload_bytes(&self, bytes: &[u8], op: &'static str) -> crate::Result<DeviceBytes<'s>> {
        self.runtime.note_host_upload();
        let device = self.alloc_bytes(bytes.len(), op)?;
        let owned = bytes.to_vec();
        let source = owned.as_ptr() as usize;
        device.with_ptr(|destination| {
            let status = unsafe {
                cudarc::driver::sys::cuMemcpyHtoDAsync_v2(
                    destination as usize as cudarc::driver::sys::CUdeviceptr,
                    source as *const std::ffi::c_void,
                    owned.len(),
                    self.scope.stream() as usize as *mut cudarc::driver::sys::CUstream_st,
                )
            };
            if status != cudarc::driver::sys::CUresult::CUDA_SUCCESS {
                return Err(crate::Error::runtime_state(
                    op,
                    format!("cuMemcpyHtoDAsync failed with {status:?}"),
                ));
            }
            Ok(())
        })?;
        // The driver may still be reading the host source, so it outlives this call through the
        // scope's completion.
        self.scope
            .retain(Box::new(owned), 0)
            .map_err(|error| crate::cuda::error::runtime_source(op, error))?;
        Ok(device)
    }

    /// Copy a device tensor into a host tensor of the same shape.
    ///
    /// # Errors
    ///
    /// [`crate::Error::RuntimeState`] when the tensor is not this runtime's allocation, and the
    /// runtime's own failure when the copy or its barrier fails.
    pub fn download_tensor<T: TensorScalar>(
        &self,
        tensor: &TypedTensor<T>,
        op: &'static str,
    ) -> crate::Result<TypedTensor<T>> {
        let (pointer, bytes) = self.address(tensor, op)?;
        // One pinned staging buffer per runtime, reused by every later download; a download that
        // cannot take the cache (a nested one) keeps its own buffer instead of blocking on it.
        //
        // Above the retained bound nothing is kept: the download stages through a temporary
        // buffer that its `Drop` releases when this call returns, so a single large readback
        // cannot pin that much memory for the runtime's lifetime (tenferro-rs #2440). The bound
        // is read while holding the same lock a limit change takes, so a concurrent
        // `set_pinned_staging_limit_bytes` cannot race a decision made from the old value.
        let accounting = &self.runtime.inner.pinned_staging_accounting;
        let mut cached = self.runtime.inner.pinned_staging.try_lock().ok();
        if cached
            .as_ref()
            .is_some_and(|_| bytes.max(1) > accounting.limit())
        {
            cached = None;
        }
        let mut fallback = PinnedStaging::empty();
        let destination = match cached.as_mut() {
            Some(slot) => {
                let entry = slot.get_or_insert_with(PinnedStaging::empty);
                let pointer = entry.ensure(bytes, op, accounting)?;
                // Only the cached buffer is retained; a temporary one never enters the count.
                accounting.record_retained(entry.bytes());
                pointer
            }
            None => fallback.ensure(bytes, op, accounting)?,
        };
        let status = unsafe {
            cudarc::driver::sys::cuMemcpyDtoHAsync_v2(
                destination,
                pointer as cudarc::driver::sys::CUdeviceptr,
                bytes,
                self.scope.stream() as usize as *mut cudarc::driver::sys::CUstream_st,
            )
        };
        if status != cudarc::driver::sys::CUresult::CUDA_SUCCESS {
            return Err(crate::Error::runtime_state(
                op,
                format!("cuMemcpyDtoHAsync failed with {status:?}"),
            ));
        }
        self.synchronize()?;
        let source = unsafe {
            std::slice::from_raw_parts(
                destination as *const T,
                bytes / std::mem::size_of::<T>().max(1),
            )
        };
        let mut values: Vec<T> = Vec::new();
        values
            .try_reserve_exact(source.len())
            .map_err(|error| crate::Error::backend_source(op, error))?;
        values.extend_from_slice(source);
        TypedTensor::<T>::from_vec_col_major(tensor.shape().to_vec(), values)
            .map_err(|error| crate::Error::runtime_state(op, error.to_string()))
    }

    /// Zero-filled device storage of `shape` for `T`, as a tensor of this runtime.
    ///
    /// # Errors
    ///
    /// [`crate::Error::OutOfMemory`] (kind `ErrorKind::OutOfMemory`) when the device pool cannot
    /// satisfy the request.
    /// [`crate::Error::RuntimeState`] when the shape does not describe a
    /// column-major tensor of `T`.
    pub fn alloc_output<T: TensorScalar>(&self, shape: &[usize]) -> crate::Result<TypedTensor<T>> {
        const OP: &str = "cuda raw alloc_output";
        let bytes = checked_output_bytes::<T>(shape, OP)?;
        let buffer = self
            .scope
            .alloc_zeroed(bytes, 256)
            .map_err(|error| crate::cuda::error::runtime_source(OP, error))?;
        // The returned tensor owns the allocation, so its own drop frees it — in this runtime's
        // stream order, after any vendor call the session enqueued.
        let storage = super::storage::fresh_storage(&self.runtime, buffer);
        TypedTensor::<T>::from_buffer_col_major(
            shape.to_vec(),
            tenferro_tensor::StorageBuffer::Backend(Box::new(storage)),
            super::transfer::placement(&self.runtime),
        )
        .map_err(|error| crate::Error::runtime_state(OP, error.to_string()))
    }

    /// Uninitialized device storage of `shape` for `T`, without enqueuing `cuMemsetD8Async`.
    ///
    /// For outputs that a launch or vendor call on this session's stream overwrites completely
    /// (for example a full-coverage kernel or a GEMM with `beta = 0`). The returned
    /// [`UninitOutput`] exposes only the raw device pointer, shape, and byte length; call
    /// [`UninitOutput::assume_init`] after every element has been written on this session's stream
    /// to obtain an owned [`TypedTensor<T>`]. Dropping the wrapper unwritten frees the allocation
    /// in this session's stream order.
    ///
    /// # Errors
    ///
    /// [`crate::Error::RuntimeState`] or [`crate::Error::RuntimeStateSource`] when `shape`
    /// overflows or does not describe a valid column-major tensor of `T`, or when scope
    /// registration fails; [`crate::Error::OutOfMemory`] when the device pool cannot satisfy the
    /// request.
    ///
    /// # Examples
    ///
    /// ```
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// use tenferro_gpu::cuda::{
    ///     download_tensor, gpu_available, upload_tensor, CudaDeviceId, CudaEngine,
    /// };
    /// use tenferro_tensor::Tensor;
    ///
    /// if gpu_available() {
    ///     let mut engine = CudaEngine::open(CudaDeviceId::from_ordinal(0))?;
    ///     let src_host = Tensor::from_vec_col_major(vec![2, 3], vec![1.0f32; 6])?;
    ///     let src = upload_tensor(engine.runtime(), &src_host)?;
    ///     let output = engine.with_raw("alloc_output_uninit_example", |session| {
    ///         let out = session.alloc_output_uninit::<f32>(&[2, 3])?;
    ///         let src_ref = session.tensor(src.as_typed::<f32>().ok_or_else(|| {
    ///             tenferro_tensor::Error::runtime_state("alloc_output_uninit_example", "expected f32")
    ///         })?)?;
    ///         // SAFETY: `copy_bytes` writes every element of `out` on `session.stream()`
    ///         // before any read.
    ///         unsafe {
    ///             session.copy_bytes(
    ///                 out.raw_ptr(),
    ///                 src_ref.raw_ptr(),
    ///                 out.byte_len(),
    ///                 "alloc_output_uninit_example",
    ///             )?;
    ///             out.assume_init()
    ///         }
    ///     })?;
    ///     let host = download_tensor(engine.runtime(), &Tensor::from_typed(output))?;
    ///     assert_eq!(host.as_slice::<f32>()?, &[1.0f32; 6]);
    /// }
    /// # Ok(())
    /// # }
    /// ```
    pub fn alloc_output_uninit<T: TensorScalar>(
        &self,
        shape: &[usize],
    ) -> crate::Result<UninitOutput<'s, T>> {
        const OP: &str = "cuda raw alloc_output_uninit";
        let bytes = checked_output_bytes::<T>(shape, OP)?;
        let buffer = self
            .scope
            .alloc_uninit(bytes, 256)
            .map_err(|error| crate::cuda::error::runtime_source(OP, error))?;
        let pointer = self
            .scope
            .register_uninit(&buffer)
            .map_err(|error| crate::cuda::error::runtime_source(OP, error))?;
        Ok(UninitOutput::new(
            self.runtime.clone(),
            buffer,
            pointer,
            shape.to_vec(),
        ))
    }

    /// A read-only device view of `tensor`.
    ///
    /// # Errors
    ///
    /// [`crate::Error::RuntimeState`] when the tensor is not this runtime's allocation.
    pub fn tensor<T: TensorScalar>(
        &self,
        tensor: &TypedTensor<T>,
    ) -> crate::Result<TensorRef<'_, T>> {
        let (pointer, bytes) = self.address(tensor, "cuda raw tensor")?;
        Ok(TensorRef {
            pointer,
            bytes,
            _tensor: std::marker::PhantomData,
        })
    }

    /// A writable device view of `tensor`.
    ///
    /// # Errors
    ///
    /// [`crate::Error::RuntimeState`] when the tensor is not this runtime's allocation,
    /// and [`crate::Error::ReadOnlyStorage`] when its storage is read-only inside
    /// tenferro (a borrowed allocation or an active read-only export).
    pub fn tensor_mut<T: TensorScalar>(
        &self,
        tensor: &TypedTensor<T>,
    ) -> crate::Result<TensorMut<'_, T>> {
        let op = "cuda raw tensor mut";
        if tensor
            .backend_buffer()
            .is_some_and(|buffer| buffer.is_read_only())
        {
            return Err(crate::Error::read_only_storage(op));
        }
        let (pointer, bytes) = self.address(tensor, op)?;
        Ok(TensorMut {
            pointer,
            bytes,
            _tensor: std::marker::PhantomData,
        })
    }

    /// The writable device span of a compact `TensorWrite`, an owned tensor or a borrowed view.
    ///
    /// This is the address of a destination the caller borrows: the first logical element and the
    /// `n_elements * size_of::<T>()` bytes that follow it. A view that starts at a nonzero element
    /// offset yields the address of that element, so a vendor call that stays inside
    /// [`TensorMut::byte_len`] never reaches the rest of the allocation. Nothing is copied,
    /// transferred or synchronized.
    ///
    /// The returned span borrows `data` mutably (and this session), so the same destination cannot
    /// be read, written or handed out again while the span is alive.
    ///
    /// # Errors
    ///
    /// - [`crate::Error::RuntimeState`] when `data` is host storage or belongs to another runtime,
    ///   and [`crate::Error::RuntimeStateSource`] when the scope refuses the span.
    /// - [`crate::Error::ReadOnlyStorage`] when the destination storage is read-only inside
    ///   tenferro (a borrowed allocation or an active read-only export).
    /// - [`crate::Error::Validation`] naming the expected (`T`) and the actual dtype when they
    ///   differ.
    /// - [`crate::Error::Unsupported`] when `data` is a view that is not compact column-major.
    ///
    /// # Examples
    ///
    /// ```
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// use tenferro_gpu::cuda::{
    ///     download_tensor, gpu_available, upload_tensor, CudaDeviceId, CudaEngine,
    /// };
    /// use tenferro_tensor::{Tensor, TensorWrite, TypedTensorWrite};
    ///
    /// if gpu_available() {
    ///     let mut engine = CudaEngine::open(CudaDeviceId::from_ordinal(0))?;
    ///     let source = upload_tensor(
    ///         engine.runtime(),
    ///         &Tensor::from_vec_col_major(vec![2], vec![5.0f32, 6.0])?,
    ///     )?;
    ///     let mut grid = upload_tensor(
    ///         engine.runtime(),
    ///         &Tensor::from_vec_col_major(vec![4], vec![0.0f32; 4])?,
    ///     )?;
    ///     // The two middle elements of `grid`.
    ///     let view = grid
    ///         .as_typed_mut::<f32>()
    ///         .ok_or("expected f32")?
    ///         .backend_region_view_mut(vec![2], vec![1], 1)?;
    ///     let mut data: TensorWrite<'_> = TypedTensorWrite::from_view(view).into_tensor_write();
    ///     engine.with_raw("tensor_write_example", |session| {
    ///         let from = session.tensor(source.as_typed::<f32>().ok_or_else(|| {
    ///             tenferro_tensor::Error::runtime_state("tensor_write_example", "expected f32")
    ///         })?)?;
    ///         let to = session.tensor_write::<f32>(&mut data, "tensor_write_example")?;
    ///         assert_eq!(to.byte_len(), from.byte_len());
    ///         // SAFETY: both spans are live, distinct allocations of this engine and hold
    ///         // `byte_len` bytes.
    ///         unsafe {
    ///             session.copy_bytes(
    ///                 to.raw_ptr(),
    ///                 from.raw_ptr(),
    ///                 to.byte_len(),
    ///                 "tensor_write_example",
    ///             )
    ///         }
    ///     })?;
    ///     let host = download_tensor(engine.runtime(), &grid)?;
    ///     assert_eq!(host.as_slice::<f32>()?, &[0.0, 5.0, 6.0, 0.0]);
    /// }
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// A second span of the same destination is refused at compile time:
    ///
    /// ```compile_fail,E0499
    /// use tenferro_gpu::cuda::raw::Session;
    /// use tenferro_tensor::TensorWrite;
    ///
    /// fn two_spans(session: &Session<'_>, data: &mut TensorWrite<'_>) -> tenferro_tensor::Result<()> {
    ///     let first = session.tensor_write::<f32>(data, "two_spans")?;
    ///     let second = session.tensor_write::<f32>(data, "two_spans")?;
    ///     assert_eq!(first.raw_ptr(), second.raw_ptr());
    ///     Ok(())
    /// }
    /// ```
    pub fn tensor_write<'a, T: TensorScalar>(
        &'a self,
        data: &'a mut TensorWrite<'_>,
        op: &'static str,
    ) -> crate::Result<TensorMut<'a, T>> {
        data.ensure_writable(op)?;
        if data.is_host_memory() {
            return Err(crate::Error::runtime_state(
                op,
                "expected a device tensor, not host storage; upload it with upload_tensor() first",
            ));
        }
        if data.dtype() != T::dtype() {
            return Err(crate::Error::dtype_mismatch(op, T::dtype(), data.dtype()));
        }
        let storage = match &*data {
            TensorWrite::Tensor(tensor) => {
                super::pending::cuda_storage(tensor).ok_or_else(|| {
                    crate::Error::runtime_state(op, "expected a CUDA allocation of this backend")
                })?
            }
            TensorWrite::View(view) => super::structural::write_region_of(view, op)?.storage,
        };
        if storage.domain() != self.runtime.allocation_domain_id() {
            return Err(crate::Error::runtime_state(
                op,
                "the tensor belongs to another runtime",
            ));
        }
        if !data.is_col_major_contiguous()? {
            return Err(crate::Error::unsupported(
                op,
                "a device write span needs a compact column-major tensor or view",
            ));
        }
        let bytes = checked_output_bytes::<T>(data.shape(), op)?;
        // An empty view may carry any offset; its span is the allocation's base and zero bytes.
        let offset = if bytes == 0 { 0 } else { data.offset() };
        let offset = usize::try_from(offset)
            .ok()
            .and_then(|offset| offset.checked_mul(std::mem::size_of::<T>()))
            .ok_or_else(|| crate::Error::runtime_state(op, "the view offset overflows usize"))?;
        let buffer = storage.allocation();
        let pointer = self
            .scope
            .register(buffer)
            .and_then(|_| self.scope.device_ptr_range(buffer, offset, bytes))
            .map_err(|error| crate::Error::runtime_state_source(op, error))?;
        Ok(TensorMut {
            pointer,
            bytes,
            _tensor: std::marker::PhantomData,
        })
    }

    /// Prove `tensor` is one of this runtime's allocations, for a vendor call that reads it.
    ///
    /// # Errors
    ///
    /// [`crate::Error::RuntimeState`] when the tensor is not this runtime's allocation.
    /// # Safety
    ///
    /// The returned address stays valid only while `tensor`'s allocation is resident on this
    /// engine; the caller must not outlive it.
    pub unsafe fn retain_tensor<T: TensorScalar>(
        &self,
        tensor: &TypedTensor<T>,
        op: &'static str,
    ) -> crate::Result<DeviceBytes<'static>> {
        let (pointer, bytes) = self.address(tensor, op)?;
        Ok(DeviceBytes {
            pointer,
            bytes,
            _session: std::marker::PhantomData,
        })
    }

    /// This session's vendor resource of type `T`, created by `init` on first use.
    ///
    /// One slot per type: the cache key carries the type name, so two resources of different types
    /// in one engine cannot collide, and the same handle is reused by every later session.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// use tenferro_gpu::cuda::{gpu_available, CudaDeviceId, CudaEngine};
    ///
    /// # #[cfg(feature = "cuda")]
    /// if gpu_available() {
    ///     let mut engine = CudaEngine::open(CudaDeviceId::from_ordinal(0))?;
    ///     // The guard borrows the session, so it stays inside the closure.
    ///     let total = engine.with_raw("resource", |session| {
    ///         let counter = session.resource(|| Ok::<u64, tenferro_tensor::Error>(7))?;
    ///         Ok(*counter + 1)
    ///     })?;
    ///     assert_eq!(total, 8);
    /// }
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Panics
    ///
    /// Only if storing the initialised resource succeeded and it is then missing from the cache,
    /// which is an internal invariant of the store above.
    ///
    /// # Errors
    ///
    /// The initialiser's failure, and the engine's when the cache is poisoned.
    pub fn resource<T: Send + Sync + 'static>(
        &self,
        init: impl FnOnce() -> crate::Result<T>,
    ) -> crate::Result<CudaResourceGuard<'_, T>> {
        let key = tenferro_runtime::ExtensionCacheKey::new(
            "tenferro.cuda.session",
            std::any::type_name::<T>(),
            0,
        );
        let mut store = self.caches.borrow_mut();
        if store.get::<T>(&key).is_none() {
            let value = init()?;
            self.resource_inits.set(self.resource_inits.get() + 1);
            store.put(key, value, 0);
        }
        let entry = std::cell::RefMut::map(store, |store| {
            store
                .get_mut::<T>(&key)
                .expect("the resource was stored above")
        });
        Ok(CudaResourceGuard { entry })
    }

    /// Compile `source`, resolve the named `kernels`, and return a [`ModuleHandle`] whose
    /// launches run on this session's stream.
    ///
    /// Compiled images are keyed by source bytes, effective compile options (always including
    /// `--fmad=true` or `--fmad=false` and any `--maxrregcount` / `extra_options`), the target
    /// architecture of this runtime's device, and the observed NVRTC and CUDA driver versions.
    ///
    /// - **In-process reuse**: loaded modules are cached per [`CudaRuntime`](super::CudaRuntime)
    ///   keyed by the artifact key, so repeated calls in the same process skip both NVRTC and
    ///   disk/module loading.
    /// - **Cross-process persistence**: compiled CUBIN images are read from and published into the
    ///   runtime's existing `TENFERRO_CUDA_ARTIFACT_CACHE` directory under the same
    ///   `TENFERRO_CUDA_ARTIFACT_CACHE_MIB` LRU bound, visible to
    ///   [`CudaRuntime::artifact_dir_stats`](super::CudaRuntime::artifact_dir_stats) and cleared
    ///   by [`CudaRuntime::clear_artifact_dir`](super::CudaRuntime::clear_artifact_dir). When
    ///   persistence is disabled (`TENFERRO_CUDA_ARTIFACT_CACHE=none`/`off`/`memory`), only the
    ///   per-runtime in-memory cache is used.
    ///
    /// # Errors
    ///
    /// [`crate::Error::Validation`] (`ValidationError::InvalidArgument`) when `source` is empty
    /// or contains a NUL byte, when any entry in `kernels` is empty, contains a NUL byte, or is
    /// missing from the compiled module, or when `options.extra_options` contains a NUL byte or a
    /// reserved flag (`--fmad`, `--maxrregcount`, `--gpu-architecture`, `-arch`);
    /// [`crate::Error::RuntimeState`] or [`crate::Error::RuntimeStateSource`] when NVRTC, the
    /// CUDA driver, module loading, or raw scope retention fails.
    ///
    /// # Examples
    ///
    /// ```
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// use tenferro_gpu::cuda::raw::ModuleOptions;
    /// use tenferro_gpu::cuda::{gpu_available, CudaDeviceId, CudaEngine};
    ///
    /// if gpu_available() {
    ///     let mut engine = CudaEngine::open(CudaDeviceId::from_ordinal(0))?;
    ///     let options = ModuleOptions {
    ///         fmad: false,
    ///         max_registers: None,
    ///         extra_options: Vec::new(),
    ///     };
    ///     let source = r#"extern "C" __global__ void noop() {}"#;
    ///     engine.with_raw("session_module_example", |session| {
    ///         let module = session.module(source, &["noop"], &options)?;
    ///         // SAFETY: `noop` takes no parameters.
    ///         unsafe {
    ///             module.launch("noop", (1, 1, 1), (1, 1, 1), 0, &mut [])?;
    ///         }
    ///         session.synchronize()
    ///     })?;
    /// }
    /// # Ok(())
    /// # }
    /// ```
    pub fn module(
        &mut self,
        source: &str,
        kernels: &[&str],
        options: &ModuleOptions,
    ) -> crate::Result<ModuleHandle<'s>> {
        let backend = super::foreign_module::CudaForeignModuleBackend::new(&self.runtime);
        let (artifact_key, loaded, functions) = {
            let mut cache = self
                .runtime
                .inner
                .foreign_modules
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            cache.get_or_load(&backend, source, kernels, options)?
        };
        // Keep the loaded `CUmodule` alive until every launch enqueued in this raw scope retires
        // on the stream, even if the per-runtime cache later evicts or clears its own entry.
        self.scope
            .retain(Box::new(std::sync::Arc::clone(&loaded)), 0)
            .map_err(|error| crate::cuda::error::runtime_source("cuda raw module", error))?;
        Ok(ModuleHandle::new(
            self.scope.stream(),
            artifact_key,
            loaded,
            functions,
        ))
    }

    /// Wait for the work enqueued on this session's stream.
    ///
    /// # Errors
    ///
    /// [`crate::Error::RuntimeStateSource`] when the stream cannot be synchronised.
    pub fn synchronize(&self) -> crate::Result<()> {
        let stream = self.scope.stream() as usize as *mut cudarc::driver::sys::CUstream_st;
        // SAFETY: the scope hands out this runtime's own stream; a barrier on it neither reads nor
        // writes an operand.
        let status = unsafe { cudarc::driver::sys::cuStreamSynchronize(stream) };
        if status != cudarc::driver::sys::CUresult::CUDA_SUCCESS {
            return Err(crate::Error::runtime_state(
                "cuda raw synchronize",
                format!("cuStreamSynchronize failed with {status:?}"),
            ));
        }
        Ok(())
    }

    fn address<T: TensorScalar>(
        &self,
        tensor: &TypedTensor<T>,
        op: &'static str,
    ) -> crate::Result<(u64, usize)> {
        let storage = match tensor.buffer() {
            StorageBuffer::Backend(buffer) => buffer
                .as_ref()
                .as_any()
                .downcast_ref::<CudaStorage>()
                .ok_or_else(|| {
                    crate::Error::runtime_state(op, "expected a CUDA allocation of this backend")
                })?,
            StorageBuffer::Host(_) => {
                return Err(crate::Error::runtime_state(
                    op,
                    "expected a device tensor, not host storage",
                ))
            }
        };
        if storage.domain() != self.runtime.allocation_domain_id() {
            return Err(crate::Error::runtime_state(
                op,
                "the tensor belongs to another runtime",
            ));
        }
        let pointer = self
            .scope
            .register(storage.allocation())
            .map_err(|error| crate::cuda::error::runtime_source(op, error))?;
        Ok((pointer, storage.bytes()))
    }
}

/// Marks a [`NativeSessionRef`](tenferro_tensor::NativeSessionRef) as this engine's, so an
/// extension can reach the concrete engine through `&mut dyn Engine`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct CudaEngineMarker;

/// Visit this engine through the tensor crate's engine trait, as an extension does.
///
/// Returns `None` when `engine` is not this backend's engine.
pub fn with_cuda_engine<B, R>(engine: &mut B, f: impl FnOnce(&mut CudaEngine) -> R) -> Option<R>
where
    B: tenferro_tensor::Engine + ?Sized,
{
    let pointer = engine
        .native_engine()?
        .into_marked_ptr::<CudaEngineMarker>()?;
    // SAFETY: only this crate's `native_engine` creates a token carrying this marker, and it points
    // that token at a live `CudaEngine`; the `&mut B` keeps the exclusive borrow for the visit.
    Some(f(unsafe { pointer.cast::<CudaEngine>().as_mut() }))
}

impl CudaEngine {
    /// Run `f` inside this engine's raw scope.
    ///
    /// Every vendor call the closure makes must be enqueued on [`Session::stream`]; a buffer the
    /// caller drops afterwards is freed in that stream's order, so the call still sees it.
    ///
    /// The scope holds this runtime's non-reentrant submission lock for the duration of `f`, so
    /// re-entering a raw scope or calling `CudaRuntime::stats` on the same runtime and thread
    /// fails fast with [`crate::Error::RuntimeState`] instead of deadlocking.
    ///
    /// # Errors
    ///
    /// [`crate::Error::RuntimeState`] when called re-entrantly on the same runtime and thread,
    /// [`crate::Error::RuntimeStateSource`] when the runtime refuses or fails to open the raw
    /// scope, and the closure's own error otherwise.
    pub fn with_raw<R>(
        &mut self,
        _op: &'static str,
        f: impl FnOnce(&mut Session<'_>) -> crate::Result<R>,
    ) -> crate::Result<R> {
        // The runtime handle is cloned first so the engine's caches can be borrowed mutably for the
        // same call.
        let runtime = self.runtime().clone();
        // The engine's own resources, not the store a run lends away: a vendor handle has to
        // outlive the run that created it.
        let caches = &self.vendor_resources;
        let resource_inits = &self.vendor_resource_inits;
        // SAFETY: the closure only reads the addresses the session registers and enqueues its work
        // on this scope's stream.
        unsafe {
            runtime
                .with_raw_locked(Vec::new(), |scope| {
                    let mut session = Session {
                        runtime: runtime.clone(),
                        resource_inits,
                        scope,
                        caches,
                    };
                    f(&mut session)
                })
                .and_then(|result| result)
        }
    }
}

/// A pinned host buffer used as the staging area of downloads.
///
/// The runtime keeps one of these and reuses it, growing on demand: pinning and unpinning a fresh
/// buffer per download cost more than the copy it staged (a 4-byte `cuMemHostAlloc` measured
/// 1.9 ms beside a 19 us device-to-host copy in the daily GPU linalg profile).
pub(crate) struct PinnedStaging {
    pointer: *mut std::ffi::c_void,
    bytes: usize,
}

/// What a runtime's download staging retains, and the bound it retains it under.
///
/// The buffer is page-locked host memory, so an unbounded one holds memory the allocator cannot
/// reclaim: a single large download would keep that much pinned for the runtime's lifetime. The
/// bound decides what is kept; a download above it stages through a temporary buffer that is
/// released when the call returns.
pub(crate) struct StagingAccounting {
    /// Bytes the cached buffer currently holds.
    retained: std::sync::atomic::AtomicUsize,
    /// Pinned allocations this runtime made for staging, growth included.
    allocations: std::sync::atomic::AtomicU64,
    /// Largest download whose staging is retained.
    limit: std::sync::atomic::AtomicUsize,
}

impl StagingAccounting {
    pub(crate) fn new(limit: usize) -> Self {
        Self {
            retained: std::sync::atomic::AtomicUsize::new(0),
            allocations: std::sync::atomic::AtomicU64::new(0),
            limit: std::sync::atomic::AtomicUsize::new(limit),
        }
    }

    pub(crate) fn retained(&self) -> usize {
        self.retained.load(std::sync::atomic::Ordering::Relaxed)
    }

    pub(crate) fn allocations(&self) -> u64 {
        self.allocations.load(std::sync::atomic::Ordering::Relaxed)
    }

    pub(crate) fn limit(&self) -> usize {
        self.limit.load(std::sync::atomic::Ordering::Relaxed)
    }

    pub(crate) fn set_limit(&self, limit: usize) {
        self.limit
            .store(limit, std::sync::atomic::Ordering::Relaxed);
    }

    /// Publish what the cached buffer holds. The runtime resets it when it releases the buffer.
    pub(crate) fn record_retained(&self, retained: usize) {
        self.retained
            .store(retained, std::sync::atomic::Ordering::Relaxed);
    }
}

// SAFETY: the buffer is a plain page-locked host allocation with no interior aliasing. It lives
// behind the runtime state's mutex, so one thread owns it at a time; the mutex needs `Send` only.
unsafe impl Send for PinnedStaging {}

impl PinnedStaging {
    /// The empty staging entry the runtime fills on its first download.
    pub(crate) fn empty() -> Self {
        Self {
            pointer: std::ptr::null_mut(),
            bytes: 0,
        }
    }

    /// Bytes this entry retains, zero for an empty one.
    pub(crate) fn bytes(&self) -> usize {
        self.bytes
    }

    /// The raw pinned allocation, which the runtime frees inside its own scope.
    pub(crate) fn pointer(&self) -> *mut std::ffi::c_void {
        self.pointer
    }

    /// A writable staging area of at least `bytes` bytes, growing once if needed.
    ///
    /// Growth allocates the replacement before releasing the old buffer, so a failed allocation
    /// leaves both the buffer and the accounting exactly as they were; every path publishes the
    /// size actually retained.
    fn ensure(
        &mut self,
        bytes: usize,
        op: &'static str,
        accounting: &StagingAccounting,
    ) -> crate::Result<*mut std::ffi::c_void> {
        let bytes = bytes.max(1);
        if self.pointer.is_null() || self.bytes < bytes {
            let mut pointer: *mut std::ffi::c_void = std::ptr::null_mut();
            let status = unsafe {
                cudarc::driver::sys::cuMemHostAlloc(
                    &mut pointer,
                    bytes,
                    cudarc::driver::sys::CU_MEMHOSTALLOC_PORTABLE,
                )
            };
            if status != cudarc::driver::sys::CUresult::CUDA_SUCCESS {
                return Err(crate::Error::runtime_state(
                    op,
                    format!("cuMemHostAlloc failed with {status:?}"),
                ));
            }
            // SAFETY: `pointer` is null or this entry's own live pinned allocation, released once
            // here after its replacement exists.
            unsafe {
                if !self.pointer.is_null() {
                    let _ = cudarc::driver::sys::cuMemFreeHost(self.pointer);
                }
            }
            self.pointer = pointer;
            self.bytes = bytes;
            accounting
                .allocations
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        Ok(self.pointer)
    }
}

impl Drop for PinnedStaging {
    fn drop(&mut self) {
        // SAFETY: the pointer came from `cuMemHostAlloc` and is freed once here.
        unsafe {
            let _ = cudarc::driver::sys::cuMemFreeHost(self.pointer);
        }
        self.bytes = 0;
    }
}

/// A vendor resource lent from the engine's extension caches for the session's life.
///
/// # Examples
///
/// ```no_run
/// use tenferro_gpu::cuda::raw::CudaResourceGuard;
///
/// fn handle_lifetime(guard: &CudaResourceGuard<'_, u64>) -> u64 {
///     // The guard dereferences to the cached resource and releases it when dropped.
///     **guard + 1
/// }
///
/// # fn main() {}
/// ```
pub struct CudaResourceGuard<'s, T> {
    entry: std::cell::RefMut<'s, T>,
}

impl<T> std::ops::Deref for CudaResourceGuard<'_, T> {
    type Target = T;

    fn deref(&self) -> &T {
        &self.entry
    }
}

impl<T> std::ops::DerefMut for CudaResourceGuard<'_, T> {
    fn deref_mut(&mut self) -> &mut T {
        &mut self.entry
    }
}

impl<T: std::fmt::Debug> std::fmt::Debug for CudaResourceGuard<'_, T> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.entry.fmt(formatter)
    }
}

#[cfg(test)]
mod tests;
