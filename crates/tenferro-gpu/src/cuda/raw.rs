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
//!   inputs and outputs, [`Session::alloc_output`] / [`Session::alloc_bytes`] give zero-filled
//!   outputs and scratch, and [`Session::alloc_output_uninit`] / [`Session::alloc_bytes_uninit`]
//!   give uninitialized outputs (wrapped in [`UninitOutput`]) and scratch without `cuMemsetD8Async`;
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

use tenferro_tensor::{StorageBuffer, TensorScalar, TypedTensor};

use super::engine::CudaEngine;
pub use super::foreign_module::{ModuleHandle, ModuleOptions};
use super::storage::CudaStorage;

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

/// Uninitialized device storage of a typed column-major output, scoped to one [`Session`].
///
/// Returned by [`Session::alloc_output_uninit`] without enqueuing `cuMemsetD8Async`. This wrapper
/// exposes only the raw device pointer, shape, and byte length — it provides no read API. Convert
/// it into an owned [`TypedTensor<T>`] via [`UninitOutput::assume_init`] only after work enqueued
/// on the owning session's stream has written every element.
///
/// Dropping an `UninitOutput` without calling [`assume_init`](Self::assume_init) frees the
/// underlying device allocation through the same stream-ordered storage path as
/// [`Session::alloc_output`].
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
///     let src_host = Tensor::from_vec_col_major(vec![2, 2], vec![1.0f32, 2.0, 3.0, 4.0])?;
///     let src = upload_tensor(engine.runtime(), &src_host)?;
///     let output = engine.with_raw("uninit_output_example", |session| {
///         let out = session.alloc_output_uninit::<f32>(&[2, 2])?;
///         assert_eq!(out.shape(), &[2, 2]);
///         let src_ref = session.tensor(src.as_typed::<f32>().ok_or_else(|| {
///             tenferro_tensor::Error::runtime_state("uninit_output_example", "expected f32")
///         })?)?;
///         // SAFETY: `out` and `src_ref` are distinct allocations of this session with equal byte
///         // lengths, and the copy writes every element of `out` on `session.stream()`.
///         unsafe {
///             session.copy_bytes(
///                 out.raw_ptr(),
///                 src_ref.raw_ptr(),
///                 out.byte_len(),
///                 "uninit_output_example",
///             )?;
///             out.assume_init()
///         }
///     })?;
///     let host = download_tensor(engine.runtime(), &Tensor::from_typed(output))?;
///     assert_eq!(host.as_slice::<f32>()?, &[1.0f32, 2.0, 3.0, 4.0]);
/// }
/// # Ok(())
/// # }
/// ```
///
/// An `UninitOutput` is scoped to its session and cannot escape
/// [`CudaEngine::with_raw`](super::CudaEngine::with_raw):
///
/// ```compile_fail,E0521
/// use tenferro_gpu::cuda::CudaEngine;
///
/// fn escape(engine: &mut CudaEngine) {
///     let _ = engine.with_raw("escape", |session| session.alloc_output_uninit::<f32>(&[4]));
/// }
/// ```
///
/// An `UninitOutput` cannot be read as a [`TypedTensor<T>`] without calling
/// [`assume_init`](Self::assume_init):
///
/// ```compile_fail,E0308
/// use tenferro_gpu::cuda::CudaEngine;
///
/// fn read_uninit(engine: &mut CudaEngine) {
///     let _ = engine.with_raw("read_uninit", |session| {
///         let out = session.alloc_output_uninit::<f32>(&[4])?;
///         session.download_tensor(&out, "read_uninit")
///     });
/// }
/// ```
pub struct UninitOutput<'s, T> {
    runtime: super::CudaRuntime,
    buffer: t4a_cuda_runtime::UninitBuffer,
    pointer: u64,
    shape: Vec<usize>,
    _session: std::marker::PhantomData<&'s ()>,
    _marker: std::marker::PhantomData<T>,
}

impl<T> std::fmt::Debug for UninitOutput<'_, T> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("UninitOutput")
            .field("shape", &self.shape)
            .field("bytes", &self.buffer.len())
            .finish_non_exhaustive()
    }
}

impl<T> UninitOutput<'_, T> {
    /// The output's raw device address, as a kernel launch or vendor binding takes it.
    ///
    /// # Examples
    ///
    /// ```
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// use tenferro_gpu::cuda::{gpu_available, CudaDeviceId, CudaEngine};
    ///
    /// if gpu_available() {
    ///     let mut engine = CudaEngine::open(CudaDeviceId::from_ordinal(0))?;
    ///     engine.with_raw("uninit_raw_ptr", |session| {
    ///         let out = session.alloc_output_uninit::<f32>(&[4])?;
    ///         assert!(!out.raw_ptr().is_null());
    ///         Ok(())
    ///     })?;
    /// }
    /// # Ok(())
    /// # }
    /// ```
    #[must_use]
    pub fn raw_ptr(&self) -> *mut std::ffi::c_void {
        self.pointer as usize as *mut std::ffi::c_void
    }

    /// Run `f` with the output's raw device address.
    ///
    /// # Examples
    ///
    /// ```
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// use tenferro_gpu::cuda::{gpu_available, CudaDeviceId, CudaEngine};
    ///
    /// if gpu_available() {
    ///     let mut engine = CudaEngine::open(CudaDeviceId::from_ordinal(0))?;
    ///     engine.with_raw("uninit_with_ptr", |session| {
    ///         let out = session.alloc_output_uninit::<f32>(&[4])?;
    ///         let ptr = out.with_ptr(|p| p);
    ///         assert_eq!(ptr, out.raw_ptr());
    ///         Ok(())
    ///     })?;
    /// }
    /// # Ok(())
    /// # }
    /// ```
    pub fn with_ptr<R>(&self, f: impl FnOnce(*mut std::ffi::c_void) -> R) -> R {
        f(self.raw_ptr())
    }

    /// Column-major shape of the output tensor.
    ///
    /// # Examples
    ///
    /// ```
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// use tenferro_gpu::cuda::{gpu_available, CudaDeviceId, CudaEngine};
    ///
    /// if gpu_available() {
    ///     let mut engine = CudaEngine::open(CudaDeviceId::from_ordinal(0))?;
    ///     engine.with_raw("uninit_shape", |session| {
    ///         let out = session.alloc_output_uninit::<f64>(&[2, 3])?;
    ///         assert_eq!(out.shape(), &[2, 3]);
    ///         Ok(())
    ///     })?;
    /// }
    /// # Ok(())
    /// # }
    /// ```
    #[must_use]
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Number of bytes in the device allocation.
    ///
    /// # Examples
    ///
    /// ```
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// use tenferro_gpu::cuda::{gpu_available, CudaDeviceId, CudaEngine};
    ///
    /// if gpu_available() {
    ///     let mut engine = CudaEngine::open(CudaDeviceId::from_ordinal(0))?;
    ///     engine.with_raw("uninit_byte_len", |session| {
    ///         let out = session.alloc_output_uninit::<f32>(&[2, 3])?;
    ///         assert_eq!(out.byte_len(), 6 * std::mem::size_of::<f32>());
    ///         Ok(())
    ///     })?;
    /// }
    /// # Ok(())
    /// # }
    /// ```
    #[must_use]
    pub fn byte_len(&self) -> usize {
        self.buffer.len()
    }
}

impl<T: TensorScalar> UninitOutput<'_, T> {
    /// Convert this uninitialized allocation into an owned [`TypedTensor<T>`].
    ///
    /// The returned tensor wraps the same allocation through the same storage path as
    /// [`Session::alloc_output`], so dropping it frees the allocation in the owning session's
    /// stream order.
    ///
    /// # Safety
    ///
    /// The caller must guarantee that:
    ///
    /// - every byte of the allocation has been written by work enqueued on this session's stream
    ///   ([`Session::stream`]) ordered before any read of the returned [`TypedTensor<T>`],
    ///   including host downloads and reads on another stream or runtime; and
    /// - every write performed through [`UninitOutput::raw_ptr`] or [`UninitOutput::with_ptr`]
    ///   stayed within the allocation's [`byte_len`](Self::byte_len) bytes.
    ///
    /// # Errors
    ///
    /// [`crate::Error::Validation`] or [`crate::Error::RuntimeState`] when the column-major
    /// tensor metadata cannot be built for `self.shape()` and the device allocation.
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
    ///     let src_host = Tensor::from_vec_col_major(vec![3], vec![7.0f32, 8.0, 9.0])?;
    ///     let src = upload_tensor(engine.runtime(), &src_host)?;
    ///     let output = engine.with_raw("assume_init_example", |session| {
    ///         let out = session.alloc_output_uninit::<f32>(&[3])?;
    ///         let src_ref = session.tensor(src.as_typed::<f32>().ok_or_else(|| {
    ///             tenferro_tensor::Error::runtime_state("assume_init_example", "expected f32")
    ///         })?)?;
    ///         // SAFETY: `copy_bytes` writes every element of `out` on `session.stream()`
    ///         // before any read of the returned tensor.
    ///         unsafe {
    ///             session.copy_bytes(
    ///                 out.raw_ptr(),
    ///                 src_ref.raw_ptr(),
    ///                 out.byte_len(),
    ///                 "assume_init_example",
    ///             )?;
    ///             out.assume_init()
    ///         }
    ///     })?;
    ///     let host = download_tensor(engine.runtime(), &Tensor::from_typed(output))?;
    ///     assert_eq!(host.as_slice::<f32>()?, &[7.0f32, 8.0, 9.0]);
    /// }
    /// # Ok(())
    /// # }
    /// ```
    pub unsafe fn assume_init(self) -> crate::Result<TypedTensor<T>> {
        // SAFETY: the caller upholds the contract that every element of this allocation was
        // written by work on this session's stream before any read.
        let buffer = unsafe { self.buffer.assume_init() };
        // The returned tensor owns the allocation, so its own drop frees it — in this runtime's
        // stream order, after any vendor call the session enqueued.
        let storage = super::storage::fresh_storage(&self.runtime, buffer);
        TypedTensor::<T>::from_buffer_col_major(
            self.shape,
            tenferro_tensor::StorageBuffer::Backend(Box::new(storage)),
            super::transfer::placement(&self.runtime),
        )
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
    /// # Errors
    ///
    /// [`crate::Error::RuntimeStateSource`] when the allocation or its zero fill fails.
    pub fn alloc_bytes(&self, nbytes: usize, op: &'static str) -> crate::Result<DeviceBytes<'s>> {
        let buffer = self
            .scope
            .alloc_zeroed(nbytes, 256)
            .map_err(|error| crate::Error::runtime_state_source(op, error))?;
        let pointer = self
            .scope
            .register(&buffer)
            .map_err(|error| crate::Error::runtime_state_source(op, error))?;
        // The allocation lives as long as this handle: it moves into the scope's keepalives so the
        // device address stays valid until the scope's completion, whatever the caller does.
        self.scope
            .retain(Box::new(buffer), nbytes)
            .map_err(|error| crate::Error::runtime_state_source(op, error))?;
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
    /// [`crate::Error::RuntimeStateSource`] when the allocation, scope registration, or keepalive
    /// retention fails.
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
            .map_err(|error| crate::Error::runtime_state_source(op, error))?;
        let pointer = self
            .scope
            .register_uninit(&buffer)
            .map_err(|error| crate::Error::runtime_state_source(op, error))?;
        // The allocation lives as long as this handle: it moves into the scope's keepalives so the
        // device address stays valid until the scope's completion, whatever the caller does.
        self.scope
            .retain(Box::new(buffer), nbytes)
            .map_err(|error| crate::Error::runtime_state_source(op, error))?;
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
    /// [`crate::Error::RuntimeState`] when the allocation or the copy is refused.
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
            .map_err(|error| crate::Error::runtime_state_source(op, error))?;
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
    /// [`crate::Error::RuntimeState`] when the allocation fails or the shape does not describe a
    /// column-major tensor of `T`.
    pub fn alloc_output<T: TensorScalar>(&self, shape: &[usize]) -> crate::Result<TypedTensor<T>> {
        const OP: &str = "cuda raw alloc_output";
        let bytes = checked_output_bytes::<T>(shape, OP)?;
        let buffer = self
            .scope
            .alloc_zeroed(bytes, 256)
            .map_err(|error| crate::Error::runtime_state_source(OP, error))?;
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
    /// overflows or does not describe a valid column-major tensor of `T`, or when the device
    /// allocation or scope registration fails.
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
            .map_err(|error| crate::Error::runtime_state_source(OP, error))?;
        let pointer = self
            .scope
            .register_uninit(&buffer)
            .map_err(|error| crate::Error::runtime_state_source(OP, error))?;
        Ok(UninitOutput {
            runtime: self.runtime.clone(),
            buffer,
            pointer,
            shape: shape.to_vec(),
            _session: std::marker::PhantomData,
            _marker: std::marker::PhantomData,
        })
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
    /// [`crate::Error::RuntimeState`] when the tensor is not this runtime's allocation.
    pub fn tensor_mut<T: TensorScalar>(
        &self,
        tensor: &TypedTensor<T>,
    ) -> crate::Result<TensorMut<'_, T>> {
        let (pointer, bytes) = self.address(tensor, "cuda raw tensor mut")?;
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
            .map_err(|error| crate::Error::runtime_state_source("cuda raw module", error))?;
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
            .map_err(|error| crate::Error::runtime_state_source(op, error))?;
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
    /// # Errors
    ///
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
