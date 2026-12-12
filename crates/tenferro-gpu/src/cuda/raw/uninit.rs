//! Session-scoped uninitialized typed output allocation for [`super::Session`].

use std::ffi::c_void;
use std::fmt;
use std::marker::PhantomData;

use tenferro_tensor::{StorageBuffer, TensorScalar, TypedTensor};

use super::super::CudaRuntime;

/// Uninitialized device storage of a typed column-major output, scoped to one [`Session`](super::Session).
///
/// Returned by [`Session::alloc_output_uninit`](super::Session::alloc_output_uninit) without enqueuing `cuMemsetD8Async`. This wrapper
/// exposes only the raw device pointer, shape, and byte length — it provides no read API. Convert
/// it into an owned [`TypedTensor<T>`] via [`UninitOutput::assume_init`] only after work enqueued
/// on the owning session's stream has written every element.
///
/// Dropping an `UninitOutput` without calling [`assume_init`](Self::assume_init) frees the
/// underlying device allocation through the same stream-ordered storage path as
/// [`Session::alloc_output`](super::Session::alloc_output).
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
/// [`CudaEngine::with_raw`](super::super::CudaEngine::with_raw):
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
    runtime: CudaRuntime,
    buffer: t4a_cuda_runtime::UninitBuffer,
    pointer: u64,
    shape: Vec<usize>,
    _session: PhantomData<&'s ()>,
    _marker: PhantomData<T>,
}

impl<T> UninitOutput<'_, T> {
    pub(super) fn new(
        runtime: CudaRuntime,
        buffer: t4a_cuda_runtime::UninitBuffer,
        pointer: u64,
        shape: Vec<usize>,
    ) -> Self {
        Self {
            runtime,
            buffer,
            pointer,
            shape,
            _session: PhantomData,
            _marker: PhantomData,
        }
    }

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
    pub fn raw_ptr(&self) -> *mut c_void {
        self.pointer as usize as *mut c_void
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
    pub fn with_ptr<R>(&self, f: impl FnOnce(*mut c_void) -> R) -> R {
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

impl<T> fmt::Debug for UninitOutput<'_, T> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("UninitOutput")
            .field("shape", &self.shape)
            .field("bytes", &self.buffer.len())
            .finish_non_exhaustive()
    }
}

impl<T: TensorScalar> UninitOutput<'_, T> {
    /// Convert this uninitialized allocation into an owned [`TypedTensor<T>`].
    ///
    /// The returned tensor wraps the same allocation through the same storage path as
    /// [`Session::alloc_output`](super::Session::alloc_output), so dropping it frees the allocation in the owning session's
    /// stream order.
    ///
    /// # Safety
    ///
    /// The caller must guarantee that:
    ///
    /// - every byte of the allocation has been written by work enqueued on this session's stream
    ///   ([`Session::stream`](super::Session::stream)) ordered before any read of the returned [`TypedTensor<T>`],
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
        let storage = super::super::storage::fresh_storage(&self.runtime, buffer);
        TypedTensor::<T>::from_buffer_col_major(
            self.shape,
            StorageBuffer::Backend(Box::new(storage)),
            super::super::transfer::placement(&self.runtime),
        )
    }
}
