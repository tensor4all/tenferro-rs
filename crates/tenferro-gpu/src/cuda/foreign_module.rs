//! Foreign-source CUDA module compilation, persistent artifact caching, and per-runtime
//! loaded-module caching for [`Session::module`](super::raw::Session::module) (issues #3036,
//! #3035, #2991).
//!
//! # Cache ownership and bounds
//!
//! - **Per-runtime in-memory cache**: owned by [`CudaRuntimeState`](super::runtime::CudaRuntimeState),
//!   dropped when the runtime drops (after stream synchronization drains any queued launches that
//!   retained a module handle). Bounded by the runtime's `module_cache_entries` (default 64) and
//!   `module_cache_bytes` (default 256 MiB), with LRU eviction. Eviction drops only the cache's
//!   reference; an active [`ModuleHandle`] or raw-scope keepalive keeps the loaded `CUmodule`
//!   alive until its queued work completes.
//! - **Cross-process persistent artifact cache**: shares the runtime's existing
//!   `TENFERRO_CUDA_ARTIFACT_CACHE` directory and `TENFERRO_CUDA_ARTIFACT_CACHE_MIB` bound
//!   (default [`t4a_cuda_runtime::DEFAULT_ARTIFACT_DIR_BYTES`], 256 MiB). Published images use
//!   the same `v1-*.cubin` / `.v1-*.tmp` naming contract as `t4a-cuda-runtime`, so they count
//!   against the same bound, appear in [`CudaRuntime::artifact_dir_stats`](super::CudaRuntime::artifact_dir_stats),
//!   and are removed by [`CudaRuntime::clear_artifact_dir`](super::CudaRuntime::clear_artifact_dir).

use std::collections::HashMap;
use std::ffi::CString;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::SystemTime;

use cudarc::driver::{result as drv, sys};
use t4a_cuda_runtime::{CompileRequest, OutputKind};

use super::runtime::CudaRuntime;

const OP: &str = "cuda raw module";

/// Domain separator folded into the persistent foreign-module artifact key.
const KEY_DOMAIN: &[u8] = b"tenferro.cuda.foreign_module.v1";

/// Monotonic per-process counter that distinguishes concurrent staging files within one PID.
static STAGING_SEQ: AtomicU64 = AtomicU64::new(0);

/// Explicit NVRTC compilation options for [`Session::module`](super::raw::Session::module).
///
/// `ModuleOptions` deliberately does not implement `Default`: every call site must state
/// [`fmad`](Self::fmad) explicitly so kernels that depend on exact floating-point operation order
/// (`fmad: false`) cannot silently compile with FMA contraction enabled.
///
/// # Examples
///
/// ```
/// use tenferro_gpu::cuda::raw::ModuleOptions;
///
/// let options = ModuleOptions {
///     fmad: false,
///     max_registers: Some(64),
///     extra_options: vec!["--std=c++17".to_string()],
/// };
/// assert!(!options.fmad);
/// assert_eq!(options.max_registers, Some(64));
/// assert_eq!(options.extra_options.len(), 1);
/// ```
///
/// `ModuleOptions` intentionally does not implement `Default`:
///
/// ```compile_fail
/// use tenferro_gpu::cuda::raw::ModuleOptions;
///
/// let _ = ModuleOptions::default();
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ModuleOptions {
    /// Whether NVRTC may contract floating-point multiply-add pairs (`--fmad=true` or
    /// `--fmad=false`).
    pub fmad: bool,
    /// Optional per-thread register cap passed to NVRTC as `--maxrregcount=N`.
    pub max_registers: Option<u32>,
    /// Additional NVRTC flags (for example `"--std=c++17"`), recorded in the artifact cache key.
    ///
    /// Flags managed by dedicated fields (`--fmad`, `--maxrregcount`) or derived from the
    /// runtime's device (`--gpu-architecture` / `-arch`) are rejected here.
    pub extra_options: Vec<String>,
}

/// A compiled and loaded foreign CUDA module scoped to one [`Session`](super::raw::Session).
///
/// Launches enqueued through this handle run on the owning session's stream, and the `'s`
/// lifetime prevents the handle from outliving the session or its
/// [`CudaRuntime`](super::CudaRuntime).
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
///     engine.with_raw("module_example", |session| {
///         let module = session.module(source, &["noop"], &options)?;
///         assert!(!module.artifact_key().is_empty());
///         // SAFETY: `noop` takes no kernel parameters.
///         unsafe {
///             module.launch("noop", (1, 1, 1), (1, 1, 1), 0, &mut [])?;
///         }
///         session.synchronize()
///     })?;
/// }
/// # Ok(())
/// # }
/// ```
///
/// A `ModuleHandle` is scoped to its session and cannot escape
/// [`CudaEngine::with_raw`](super::CudaEngine::with_raw):
///
/// ```compile_fail
/// use tenferro_gpu::cuda::raw::{ModuleHandle, ModuleOptions};
/// use tenferro_gpu::cuda::CudaEngine;
///
/// fn escape(engine: &mut CudaEngine) -> tenferro_tensor::Result<ModuleHandle<'_>> {
///     let options = ModuleOptions {
///         fmad: false,
///         max_registers: None,
///         extra_options: Vec::new(),
///     };
///     engine.with_raw("escape", |session| {
///         session.module("extern \"C\" __global__ void noop() {}", &["noop"], &options)
///     })
/// }
/// ```
pub struct ModuleHandle<'s> {
    stream: sys::CUstream,
    artifact_key: String,
    #[allow(dead_code)] // Keeps the CUmodule alive for the handle's lifetime.
    loaded: Arc<LoadedCuModule>,
    functions: HashMap<String, CachedCuFunction>,
    // Tied to the session lifetime `'s` and `!Send + !Sync` like `RawScope`.
    _session: std::marker::PhantomData<(*const (), &'s ())>,
}

impl std::fmt::Debug for ModuleHandle<'_> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ModuleHandle")
            .field("artifact_key", &self.artifact_key)
            .field("kernels", &self.functions.len())
            .finish()
    }
}

impl<'s> ModuleHandle<'s> {
    pub(crate) fn new(
        stream: u64,
        artifact_key: String,
        loaded: Arc<LoadedCuModule>,
        functions: HashMap<String, CachedCuFunction>,
    ) -> Self {
        Self {
            stream: stream as usize as sys::CUstream,
            artifact_key,
            loaded,
            functions,
            _session: std::marker::PhantomData,
        }
    }

    /// The deterministic artifact cache key for this module.
    ///
    /// Two calls with the same source, effective compile options, target architecture, NVRTC
    /// version, and driver version produce the same key across processes.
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
    ///     engine.with_raw("artifact_key_example", |session| {
    ///         let first = session.module(source, &["noop"], &options)?;
    ///         let second = session.module(source, &["noop"], &options)?;
    ///         assert_eq!(first.artifact_key(), second.artifact_key());
    ///         Ok(())
    ///     })?;
    /// }
    /// # Ok(())
    /// # }
    /// ```
    #[must_use]
    pub fn artifact_key(&self) -> &str {
        &self.artifact_key
    }

    /// Return the bound CUDA driver function handle for `kernel`.
    ///
    /// `kernel` must be one of the entry points requested in
    /// [`Session::module`](super::raw::Session::module). The handle is valid only while this
    /// session is active.
    ///
    /// # Errors
    ///
    /// [`crate::Error::Validation`] (`ValidationError::InvalidArgument`) when `kernel` was not
    /// requested when loading this module handle.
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
    ///     engine.with_raw("function_example", |session| {
    ///         let module = session.module(source, &["noop"], &options)?;
    ///         let func = module.function("noop")?;
    ///         assert!(!func.is_null());
    ///         Ok(())
    ///     })?;
    /// }
    /// # Ok(())
    /// # }
    /// ```
    pub fn function(&self, kernel: &str) -> crate::Result<sys::CUfunction> {
        self.functions
            .get(kernel)
            .map(|entry| entry.0)
            .ok_or_else(|| {
                crate::Error::invalid_argument(
                    OP,
                    "kernel",
                    format!("kernel `{kernel}` was not requested when loading this module"),
                )
            })
    }

    /// Enqueue a launch of `kernel` on this session's stream.
    ///
    /// # Safety
    ///
    /// `params` must match `kernel`'s CUDA C++ parameter ABI in count, order, type, and
    /// alignment; every device pointer passed inside `params` must be valid on this runtime for
    /// the duration of the enqueued work; and the kernel must not read or write out of bounds or
    /// introduce data races on the session stream.
    ///
    /// # Errors
    ///
    /// [`crate::Error::Validation`] (`ValidationError::InvalidArgument`) when `kernel` was not
    /// requested when loading this module handle or when any grid or block dimension is zero;
    /// [`crate::Error::RuntimeState`] when `cuLaunchKernel` reports a driver failure.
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
    ///     engine.with_raw("launch_example", |session| {
    ///         let module = session.module(source, &["noop"], &options)?;
    ///         // SAFETY: `noop` takes no kernel parameters.
    ///         unsafe {
    ///             module.launch("noop", (1, 1, 1), (1, 1, 1), 0, &mut [])?;
    ///         }
    ///         session.synchronize()
    ///     })?;
    /// }
    /// # Ok(())
    /// # }
    /// ```
    pub unsafe fn launch(
        &self,
        kernel: &str,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        shared_mem_bytes: u32,
        params: &mut [*mut std::ffi::c_void],
    ) -> crate::Result<()> {
        if grid.0 == 0 || grid.1 == 0 || grid.2 == 0 {
            return Err(crate::Error::invalid_argument(
                OP,
                "grid",
                "grid dimensions must be non-zero",
            ));
        }
        if block.0 == 0 || block.1 == 0 || block.2 == 0 {
            return Err(crate::Error::invalid_argument(
                OP,
                "block",
                "block dimensions must be non-zero",
            ));
        }
        let func = self.function(kernel)?;
        let kernel_params = if params.is_empty() {
            std::ptr::null_mut()
        } else {
            params.as_mut_ptr()
        };
        // SAFETY: forwarded to the caller's ABI contract; `func` is owned by `self.loaded`, which
        // is retained both by `self` and by the enclosing raw scope's retirement keepalive, and
        // `self.stream` is the owning session's live CUDA stream.
        let status = unsafe {
            sys::cuLaunchKernel(
                func,
                grid.0,
                grid.1,
                grid.2,
                block.0,
                block.1,
                block.2,
                shared_mem_bytes,
                self.stream,
                kernel_params,
                std::ptr::null_mut(),
            )
        };
        if status != sys::CUresult::CUDA_SUCCESS {
            return Err(crate::Error::runtime_state(
                OP,
                format!("cuLaunchKernel(`{kernel}`) failed with {status:?}"),
            ));
        }
        Ok(())
    }
}

/// One resolved CUDA driver function handle owned by a [`LoadedCuModule`].
#[derive(Clone, Copy)]
pub(crate) struct CachedCuFunction(sys::CUfunction);

// SAFETY: a `CUfunction` handle is context-scoped and process-wide, never thread-affine; it is
// only launched inside an active raw scope on the owning runtime's context and while its
// `LoadedCuModule` is retained.
unsafe impl Send for CachedCuFunction {}
unsafe impl Sync for CachedCuFunction {}

/// One loaded CUDA driver module owned by a runtime's foreign-module cache and/or active scope
/// keepalives.
pub(crate) struct LoadedCuModule {
    context: sys::CUcontext,
    module: sys::CUmodule,
}

// SAFETY: `CUmodule` and `CUcontext` are process-wide handles, not thread-affine; every driver
// call activates `self.context` (or runs inside an active raw scope whose context matches it).
unsafe impl Send for LoadedCuModule {}
unsafe impl Sync for LoadedCuModule {}

impl Drop for LoadedCuModule {
    fn drop(&mut self) {
        if self.module.is_null() {
            return;
        }
        let previous = drv::ctx::get_current().ok().flatten();
        let switched = if previous != Some(self.context) {
            if self.context.is_null() {
                return;
            }
            // SAFETY: `self.context` was the active CUDA context when `self.module` was loaded.
            // If it can no longer be activated (e.g., teardown), leak safely instead of unloading
            // against the wrong context.
            if unsafe { drv::ctx::set_current(self.context) }.is_err() {
                return;
            }
            true
        } else {
            false
        };
        // SAFETY: `self.module` was loaded on `self.context`, this is the last strong reference
        // after every queued launch has retired, and `self.context` is current above.
        unsafe {
            let _ = drv::module::unload(self.module);
            if switched {
                match previous {
                    Some(prev) => {
                        let _ = drv::ctx::set_current(prev);
                    }
                    None => {
                        let _ = drv::ctx::set_current(std::ptr::null_mut());
                    }
                }
            }
        }
    }
}

/// Compiler and module-loader boundary so host-side tests can drive the full cache pipeline
/// without CUDA hardware or `libnvrtc`.
pub(crate) trait ForeignModuleBackend {
    type LoadedModule: Send + Sync + 'static;
    type Function: Copy;

    fn target_arch(&self) -> String;
    fn nvrtc_version(&self) -> crate::Result<String>;
    fn driver_version(&self) -> crate::Result<String>;
    fn compile(
        &self,
        source: &str,
        effective_options: &[String],
        arch: &str,
    ) -> crate::Result<Vec<u8>>;
    fn load_module(&self, image: &[u8]) -> crate::Result<Self::LoadedModule>;
    fn resolve_function(
        &self,
        module: &Self::LoadedModule,
        kernel: &str,
    ) -> crate::Result<Self::Function>;
}

/// Real CUDA/NVRTC backend used by [`Session::module`](super::raw::Session::module).
pub(crate) struct CudaForeignModuleBackend<'a> {
    runtime: &'a CudaRuntime,
}

impl<'a> CudaForeignModuleBackend<'a> {
    pub(crate) fn new(runtime: &'a CudaRuntime) -> Self {
        Self { runtime }
    }
}

impl ForeignModuleBackend for CudaForeignModuleBackend<'_> {
    type LoadedModule = LoadedCuModule;
    type Function = CachedCuFunction;

    fn target_arch(&self) -> String {
        let capability = self.runtime.device_info().compute_capability();
        format!("sm_{}{}", capability.major, capability.minor)
    }

    fn nvrtc_version(&self) -> crate::Result<String> {
        t4a_cuda_runtime::nvrtc_version()
            .map_err(|error| crate::cuda::error::runtime_source(OP, error))
    }

    fn driver_version(&self) -> crate::Result<String> {
        let mut version: std::ffi::c_int = 0;
        // SAFETY: `version` is a valid out-pointer and the CUDA driver is already initialized by
        // the open `CudaRuntime`.
        let status = unsafe { sys::cuDriverGetVersion(&mut version) };
        if status != sys::CUresult::CUDA_SUCCESS {
            return Err(crate::Error::runtime_state(
                OP,
                format!("cuDriverGetVersion failed with {status:?}"),
            ));
        }
        Ok(version.to_string())
    }

    fn compile(
        &self,
        source: &str,
        effective_options: &[String],
        arch: &str,
    ) -> crate::Result<Vec<u8>> {
        let mut request = CompileRequest::new("foreign", source);
        request.output = OutputKind::Cubin;
        request.arch = Some(arch.to_owned());
        request.options = effective_options.to_vec();
        let artifact = t4a_cuda_runtime::compile(&request)
            .map_err(|error| crate::cuda::error::runtime_source(OP, error))?;
        Ok(artifact.image().to_vec())
    }

    fn load_module(&self, image: &[u8]) -> crate::Result<Self::LoadedModule> {
        if image.is_empty() {
            return Err(crate::Error::runtime_state(
                OP,
                "compiled CUDA image is empty",
            ));
        }
        let context = drv::ctx::get_current()
            .map_err(|error| crate::cuda::error::runtime_source(OP, error))?
            .ok_or_else(|| {
                crate::Error::runtime_state(OP, "no current CUDA context while loading module")
            })?;
        // Append a trailing NUL byte (matching `t4a_cuda_runtime::kernel::bind`) so both CUBIN
        // and PTX buffers are safely terminated for `cuModuleLoadData`.
        let mut terminated = Vec::with_capacity(image.len() + 1);
        terminated.extend_from_slice(image);
        terminated.push(0);
        // SAFETY: `terminated` is valid for the duration of the call and the runtime's CUDA
        // context is current inside the raw scope.
        let module = unsafe { drv::module::load_data(terminated.as_ptr().cast()) }
            .map_err(|error| crate::cuda::error::runtime_source(OP, error))?;
        Ok(LoadedCuModule { context, module })
    }

    fn resolve_function(
        &self,
        module: &Self::LoadedModule,
        kernel: &str,
    ) -> crate::Result<Self::Function> {
        let name = CString::new(kernel).map_err(|_| {
            crate::Error::invalid_argument(OP, "kernels", "kernel name contains a NUL byte")
        })?;
        // SAFETY: `module.module` is live and the owning CUDA context is current inside the raw
        // scope.
        match unsafe { drv::module::get_function(module.module, name) } {
            Ok(function) => Ok(CachedCuFunction(function)),
            Err(error) if error.0 == sys::CUresult::CUDA_ERROR_NOT_FOUND => {
                Err(crate::Error::invalid_argument(
                    OP,
                    "kernels",
                    format!("kernel entry point `{kernel}` not found in compiled module"),
                ))
            }
            Err(error) => Err(crate::cuda::error::runtime_source(OP, error)),
        }
    }
}

/// One loaded foreign module retained in the per-runtime LRU cache.
struct CachedModule<M, F> {
    key: String,
    module: Arc<M>,
    functions: HashMap<String, F>,
    retained_bytes: usize,
}

/// Per-runtime loaded-module cache backed by the runtime's shared persistent artifact directory.
pub(crate) struct ForeignModuleCache<M, F> {
    dir: Option<PathBuf>,
    dir_max_bytes: u64,
    entries: Vec<CachedModule<M, F>>,
    bytes: usize,
    max_entries: usize,
    max_bytes: usize,
    compile_attempts: u64,
    module_loads: u64,
    artifact_cache_hits: u64,
    disk_hits: u64,
    disk_writes: u64,
    dir_evictions: u64,
}

/// Counters reported by [`ForeignModuleCache`] for runtime stats and tests.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct ForeignModuleCounters {
    pub(crate) compile_attempts: u64,
    pub(crate) module_loads: u64,
    pub(crate) artifact_cache_hits: u64,
    pub(crate) disk_hits: u64,
    pub(crate) disk_writes: u64,
    pub(crate) dir_evictions: u64,
}

impl<M, F: Copy> ForeignModuleCache<M, F> {
    pub(crate) fn new(
        dir: Option<PathBuf>,
        dir_max_bytes: u64,
        max_entries: usize,
        max_bytes: usize,
    ) -> Self {
        Self {
            dir,
            dir_max_bytes,
            entries: Vec::new(),
            bytes: 0,
            max_entries,
            max_bytes,
            compile_attempts: 0,
            module_loads: 0,
            artifact_cache_hits: 0,
            disk_hits: 0,
            disk_writes: 0,
            dir_evictions: 0,
        }
    }

    pub(crate) fn set_dir_max_bytes(&mut self, max_bytes: u64) {
        self.dir_max_bytes = max_bytes;
    }

    pub(crate) fn counters(&self) -> ForeignModuleCounters {
        ForeignModuleCounters {
            compile_attempts: self.compile_attempts,
            module_loads: self.module_loads,
            artifact_cache_hits: self.artifact_cache_hits,
            disk_hits: self.disk_hits,
            disk_writes: self.disk_writes,
            dir_evictions: self.dir_evictions,
        }
    }

    /// Number of loaded modules currently retained in memory.
    #[cfg(test)]
    pub(crate) fn in_memory_len(&self) -> usize {
        self.entries.len()
    }

    /// Drop every cached loaded module reference.
    pub(crate) fn clear_in_memory(&mut self) {
        self.entries.clear();
        self.bytes = 0;
    }

    /// Leak every cached loaded module reference without running destructors (used only when
    /// runtime teardown fails to prove stream completion).
    pub(crate) fn forget_in_memory(&mut self) {
        let leaked = std::mem::take(&mut self.entries);
        self.bytes = 0;
        std::mem::forget(leaked);
    }

    /// Look up, read from disk, or compile and load `source` with `options`, then resolve every
    /// kernel named in `kernels`.
    pub(crate) fn get_or_load<B>(
        &mut self,
        backend: &B,
        source: &str,
        kernels: &[&str],
        options: &ModuleOptions,
    ) -> crate::Result<(String, Arc<M>, HashMap<String, F>)>
    where
        B: ForeignModuleBackend<LoadedModule = M, Function = F>,
    {
        validate_source_and_kernels(source, kernels)?;
        let effective_options = effective_compile_options(options)?;
        let arch = backend.target_arch();
        let nvrtc_version = backend.nvrtc_version()?;
        let driver_version = backend.driver_version()?;
        let key = foreign_artifact_key(
            source,
            &effective_options,
            &arch,
            &nvrtc_version,
            &driver_version,
        );

        // 1. Per-runtime in-memory module map hit: skips NVRTC, disk read, and module load.
        if let Some(position) = self.entries.iter().position(|entry| entry.key == key) {
            let mut entry = self.entries.remove(position);
            self.artifact_cache_hits += 1;
            let resolved =
                resolve_kernels_into(backend, &entry.module, &mut entry.functions, kernels);
            let module = Arc::clone(&entry.module);
            self.entries.push(entry);
            return resolved.map(|functions| (key, module, functions));
        }

        // 2. Shared persistent artifact directory hit: skips NVRTC, loads image from disk.
        let image = if let Some(image) = self.read_persistent_image(&key) {
            self.artifact_cache_hits += 1;
            self.disk_hits += 1;
            image
        } else {
            // 3. Cache miss: compile through NVRTC and publish into the shared artifact dir.
            self.compile_attempts += 1;
            let image = backend.compile(source, &effective_options, &arch)?;
            self.write_persistent_image(&key, &image);
            image
        };

        let retained_bytes = image.len();
        let module = Arc::new(backend.load_module(&image)?);
        self.module_loads += 1;

        let mut cached_functions = HashMap::new();
        let resolved = resolve_kernels_into(backend, &module, &mut cached_functions, kernels);

        // Cache the valid loaded module even if a caller-supplied kernel name was missing, so a
        // subsequent retry with the right kernel name does not reload the CUBIN.
        self.insert_in_memory(CachedModule {
            key: key.clone(),
            module: Arc::clone(&module),
            functions: cached_functions,
            retained_bytes,
        });

        resolved.map(|functions| (key, module, functions))
    }

    fn insert_in_memory(&mut self, entry: CachedModule<M, F>) {
        if self.max_entries == 0 || entry.retained_bytes > self.max_bytes {
            return;
        }
        while !self.entries.is_empty()
            && (self.entries.len() >= self.max_entries
                || self.bytes.saturating_add(entry.retained_bytes) > self.max_bytes)
        {
            let evicted = self.entries.remove(0);
            self.bytes = self.bytes.saturating_sub(evicted.retained_bytes);
        }
        self.bytes = self.bytes.saturating_add(entry.retained_bytes);
        self.entries.push(entry);
    }

    fn read_persistent_image(&self, key: &str) -> Option<Vec<u8>> {
        let dir = self.dir.as_ref()?;
        let path = dir.join(persistent_filename(key));
        let image = std::fs::read(&path).ok()?;
        if image.is_empty() {
            return None;
        }
        touch_best_effort(&path);
        Some(image)
    }

    fn write_persistent_image(&mut self, key: &str, image: &[u8]) {
        let Some(dir) = self.dir.clone() else {
            return;
        };
        let image_len = image.len() as u64;
        // An image larger than the whole bound is never published and must not evict existing
        // entries, matching `t4a_cuda_runtime::ArtifactCache::write_dir`.
        if image_len == 0 || image_len > self.dir_max_bytes {
            return;
        }
        let name = persistent_filename(key);
        let seq = STAGING_SEQ.fetch_add(1, Ordering::Relaxed);
        let staged = dir.join(format!(".{name}.{}.{seq}.tmp", std::process::id()));
        if std::fs::create_dir_all(&dir)
            .and_then(|()| std::fs::write(&staged, image))
            .is_err()
        {
            drop(std::fs::remove_file(&staged));
            return;
        }
        // Trim existing `v1-*.{ptx,cubin}` entries to `dir_max_bytes - image_len` *before*
        // renaming the staging file into place. That reuses `t4a_cuda_runtime::trim_artifact_dir`
        // directly (covering both catalogue and foreign images under the shared LRU bound) while
        // guaranteeing the freshly written image cannot be evicted on coarse-mtime filesystems.
        let target_before_publish = self.dir_max_bytes - image_len;
        if let Ok(evicted) = t4a_cuda_runtime::trim_artifact_dir(&dir, target_before_publish) {
            self.dir_evictions += evicted.entries as u64;
        }
        let published = std::fs::rename(&staged, dir.join(&name));
        if published.is_ok() {
            self.disk_writes += 1;
        } else {
            drop(std::fs::remove_file(&staged));
        }
    }
}

fn resolve_kernels_into<B, M, F: Copy>(
    backend: &B,
    module: &M,
    cache: &mut HashMap<String, F>,
    kernels: &[&str],
) -> crate::Result<HashMap<String, F>>
where
    B: ForeignModuleBackend<LoadedModule = M, Function = F>,
{
    let mut selected = HashMap::with_capacity(kernels.len());
    for &kernel in kernels {
        let function = if let Some(&cached) = cache.get(kernel) {
            cached
        } else {
            let resolved = backend.resolve_function(module, kernel)?;
            cache.insert(kernel.to_owned(), resolved);
            resolved
        };
        selected.insert(kernel.to_owned(), function);
    }
    Ok(selected)
}

fn validate_source_and_kernels(source: &str, kernels: &[&str]) -> crate::Result<()> {
    if source.trim().is_empty() {
        return Err(crate::Error::invalid_argument(
            OP,
            "source",
            "CUDA kernel source must not be empty",
        ));
    }
    if source.contains('\0') {
        return Err(crate::Error::invalid_argument(
            OP,
            "source",
            "CUDA kernel source contains an interior NUL byte",
        ));
    }
    for &kernel in kernels {
        if kernel.is_empty() {
            return Err(crate::Error::invalid_argument(
                OP,
                "kernels",
                "kernel entry point name must not be empty",
            ));
        }
        if kernel.contains('\0') {
            return Err(crate::Error::invalid_argument(
                OP,
                "kernels",
                "kernel entry point name contains an interior NUL byte",
            ));
        }
    }
    Ok(())
}

/// Build the effective NVRTC option list (excluding `--gpu-architecture`, which `CompileRequest`
/// appends from `arch`) and reject flags that conflict with dedicated fields or the runtime's
/// target architecture.
pub(crate) fn effective_compile_options(options: &ModuleOptions) -> crate::Result<Vec<String>> {
    for option in &options.extra_options {
        if option.contains('\0') {
            return Err(crate::Error::invalid_argument(
                OP,
                "extra_options",
                "compile option contains an interior NUL byte",
            ));
        }
        if matches_flag(option, "--fmad", "-fmad") {
            return Err(crate::Error::invalid_argument(
                OP,
                "extra_options",
                format!(
                    "option `{option}` conflicts with `ModuleOptions::fmad`; set `options.fmad` instead"
                ),
            ));
        }
        if matches_flag(option, "--maxrregcount", "-maxrregcount") {
            return Err(crate::Error::invalid_argument(
                OP,
                "extra_options",
                format!(
                    "option `{option}` conflicts with `ModuleOptions::max_registers`; set `options.max_registers` instead"
                ),
            ));
        }
        if matches_flag(option, "--gpu-architecture", "-arch") {
            return Err(crate::Error::invalid_argument(
                OP,
                "extra_options",
                format!(
                    "option `{option}` conflicts with the runtime's target architecture; omit architecture flags from `extra_options`"
                ),
            ));
        }
    }

    let mut effective = Vec::with_capacity(
        1 + usize::from(options.max_registers.is_some()) + options.extra_options.len(),
    );
    effective.push(if options.fmad {
        "--fmad=true".to_owned()
    } else {
        "--fmad=false".to_owned()
    });
    if let Some(max_registers) = options.max_registers {
        effective.push(format!("--maxrregcount={max_registers}"));
    }
    effective.extend(options.extra_options.iter().cloned());
    Ok(effective)
}

fn matches_flag(option: &str, long: &str, short: &str) -> bool {
    let trimmed = option.trim();
    for flag in [long, short] {
        if trimmed == flag
            || trimmed
                .strip_prefix(flag)
                .is_some_and(|rest| rest.starts_with('='))
        {
            return true;
        }
    }
    false
}

/// Persistent artifact filename matching `t4a_cuda_runtime`'s `v1-*.cubin` contract.
pub(crate) fn persistent_filename(key: &str) -> String {
    format!("v1-foreign-{key}.cubin")
}

/// Deterministic 256-bit (64 lowercase hex characters) cache key over every input that changes
/// the compiled image: source bytes, effective compile options (including `--fmad=...`), target
/// architecture, output kind, NVRTC version, and CUDA driver version.
pub(crate) fn foreign_artifact_key(
    source: &str,
    effective_options: &[String],
    arch: &str,
    nvrtc_version: &str,
    driver_version: &str,
) -> String {
    let mut hasher = Sha256::new();
    let mut feed_field = |bytes: &[u8]| {
        hasher.update(&(bytes.len() as u64).to_le_bytes());
        hasher.update(bytes);
    };
    feed_field(KEY_DOMAIN);
    feed_field(source.as_bytes());
    feed_field(&(effective_options.len() as u64).to_le_bytes());
    for option in effective_options {
        feed_field(option.as_bytes());
    }
    feed_field(arch.as_bytes());
    feed_field(b"cubin");
    feed_field(nvrtc_version.as_bytes());
    feed_field(driver_version.as_bytes());
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(digest.len() * 2);
    for byte in digest {
        use std::fmt::Write;
        let _ = write!(&mut hex, "{byte:02x}");
    }
    hex
}

fn touch_best_effort(path: &Path) {
    drop(
        std::fs::File::options()
            .write(true)
            .open(path)
            .and_then(|file| file.set_modified(SystemTime::now())),
    );
}

/// Self-contained FIPS 180-4 SHA-256 hasher for deterministic cross-process artifact keys without
/// adding a crate dependency to `tenferro-gpu`.
struct Sha256 {
    state: [u32; 8],
    block: [u8; 64],
    block_len: usize,
    total_len: u64,
}

impl Sha256 {
    const INIT: [u32; 8] = [
        0x6a09_e667,
        0xbb67_ae85,
        0x3c6e_f372,
        0xa54f_f53a,
        0x510e_527f,
        0x9b05_688c,
        0x1f83_d9ab,
        0x5be0_cd19,
    ];

    const K: [u32; 64] = [
        0x428a_2f98,
        0x7137_4491,
        0xb5c0_fbcf,
        0xe9b5_dba5,
        0x3956_c25b,
        0x59f1_11f1,
        0x923f_82a4,
        0xab1c_5ed5,
        0xd807_aa98,
        0x1283_5b01,
        0x2431_85be,
        0x550c_7dc3,
        0x72be_5d74,
        0x80de_b1fe,
        0x9bdc_06a7,
        0xc19b_f174,
        0xe49b_69c1,
        0xefbe_4786,
        0x0fc1_9dc6,
        0x240c_a1cc,
        0x2de9_2c6f,
        0x4a74_84aa,
        0x5cb0_a9dc,
        0x76f9_88da,
        0x983e_5152,
        0xa831_c66d,
        0xb003_27c8,
        0xbf59_7fc7,
        0xc6e0_0bf3,
        0xd5a7_9147,
        0x06ca_6351,
        0x1429_2967,
        0x27b7_0a85,
        0x2e1b_2138,
        0x4d2c_6dfc,
        0x5338_0d13,
        0x650a_7354,
        0x766a_0abb,
        0x81c2_c92e,
        0x9272_2c85,
        0xa2bf_e8a1,
        0xa81a_664b,
        0xc24b_8b70,
        0xc76c_51a3,
        0xd192_e819,
        0xd699_0624,
        0xf40e_3585,
        0x106a_a070,
        0x19a4_c116,
        0x1e37_6c08,
        0x2748_774c,
        0x34b0_bcb5,
        0x391c_0cb3,
        0x4ed8_aa4a,
        0x5b9c_ca4f,
        0x682e_6ff3,
        0x748f_82ee,
        0x78a5_636f,
        0x84c8_7814,
        0x8cc7_0208,
        0x90be_fffa,
        0xa450_6ceb,
        0xbef9_a3f7,
        0xc671_78f2,
    ];

    fn new() -> Self {
        Self {
            state: Self::INIT,
            block: [0; 64],
            block_len: 0,
            total_len: 0,
        }
    }

    fn update(&mut self, mut data: &[u8]) {
        self.total_len = self.total_len.wrapping_add(data.len() as u64);
        if self.block_len > 0 {
            let take = (64 - self.block_len).min(data.len());
            self.block[self.block_len..self.block_len + take].copy_from_slice(&data[..take]);
            self.block_len += take;
            data = &data[take..];
            if self.block_len == 64 {
                let block = self.block;
                self.compress(&block);
                self.block_len = 0;
            }
        }
        while data.len() >= 64 {
            let mut block = [0u8; 64];
            block.copy_from_slice(&data[..64]);
            self.compress(&block);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.block[..data.len()].copy_from_slice(data);
            self.block_len = data.len();
        }
    }

    fn finalize(mut self) -> [u8; 32] {
        let bit_len = self.total_len.wrapping_mul(8);
        self.block[self.block_len] = 0x80;
        self.block_len += 1;
        if self.block_len > 56 {
            self.block[self.block_len..].fill(0);
            let block = self.block;
            self.compress(&block);
            self.block.fill(0);
        } else {
            self.block[self.block_len..56].fill(0);
        }
        self.block[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let block = self.block;
        self.compress(&block);
        let mut out = [0u8; 32];
        for (index, word) in self.state.iter().enumerate() {
            out[index * 4..index * 4 + 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for (slot, chunk) in w.iter_mut().zip(block.as_chunks::<4>().0) {
            *slot = u32::from_be_bytes(*chunk);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.state;
        for (&k, &word) in Self::K.iter().zip(w.iter()) {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(k)
                .wrapping_add(word);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        self.state[0] = self.state[0].wrapping_add(a);
        self.state[1] = self.state[1].wrapping_add(b);
        self.state[2] = self.state[2].wrapping_add(c);
        self.state[3] = self.state[3].wrapping_add(d);
        self.state[4] = self.state[4].wrapping_add(e);
        self.state[5] = self.state[5].wrapping_add(f);
        self.state[6] = self.state[6].wrapping_add(g);
        self.state[7] = self.state[7].wrapping_add(h);
    }
}

#[cfg(test)]
mod tests;
