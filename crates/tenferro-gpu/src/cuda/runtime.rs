//! The runtime handle: one `t4a-cuda-runtime` runtime, one device, one allocation
//! domain, one submission lock for explicit host transfers.

use std::sync::{Arc, Mutex};

use tenferro_tensor::AllocationDomainId;

use crate::cuda::{CudaDeviceError, CudaDeviceId, CudaDeviceInfo};

/// Identity of one opened runtime; equal only for clones of the same handle.
#[derive(Debug, Clone)]
pub struct CudaRuntimeIdentity {
    marker: Arc<u8>,
}

impl CudaRuntimeIdentity {
    fn fresh() -> Self {
        Self {
            marker: Arc::new(0),
        }
    }
}

impl PartialEq for CudaRuntimeIdentity {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.marker, &other.marker)
    }
}

impl Eq for CudaRuntimeIdentity {}

impl std::hash::Hash for CudaRuntimeIdentity {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        // The marker allocation is retained by every clone, so its address is
        // move- and clone-invariant while an identity is witnessed.
        state.write_usize(Arc::as_ptr(&self.marker) as usize);
    }
}

std::thread_local! {
    /// Addresses of the runtimes whose context this thread has already activated.
    ///
    /// The raw scope takes the runtime's submission lock, so a second activation on the same
    /// thread would block forever; nesting is legal because the context is already current.
    static ACTIVATED_CONTEXTS: std::cell::RefCell<Vec<usize>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// One activation level of a runtime's context on this thread.
pub(crate) struct ActivatedContext {
    key: usize,
    /// Whether this call found the context already active on this thread.
    nested: bool,
    /// `Some` when this call pushed a level; dropping it pops the level again, including on a
    /// panic, so a leaked level cannot make a later activation silently skip the context.
    pushed: bool,
}

impl ActivatedContext {
    /// Enter `runtime`'s context, reporting whether this thread was already inside it.
    fn enter(runtime: &CudaRuntime) -> ActivatedContext {
        let key = Arc::as_ptr(&runtime.inner) as usize;
        let nested = ACTIVATED_CONTEXTS.with(|active| {
            let mut active = active.borrow_mut();
            if active.contains(&key) {
                true
            } else {
                active.push(key);
                false
            }
        });
        ActivatedContext {
            key,
            nested,
            pushed: !nested,
        }
    }
}

impl Drop for ActivatedContext {
    fn drop(&mut self) {
        if self.pushed {
            ACTIVATED_CONTEXTS.with(|active| {
                active.borrow_mut().retain(|entry| *entry != self.key);
            });
        }
    }
}

std::thread_local! {
    /// Addresses of the runtimes whose raw scope is currently active on this thread.
    ///
    /// [`CudaRuntime::with_raw_locked`] holds the runtime's non-reentrant submission mutex for the
    /// duration of its closure. Re-entering a raw scope or calling [`CudaRuntime::stats`] on the
    /// same runtime and thread checks this table first and fails fast with
    /// [`crate::Error::RuntimeState`] instead of deadlocking silently.
    static ACTIVE_RAW_SCOPES: std::cell::RefCell<Vec<usize>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// One active raw scope of a runtime on this thread.
///
/// Dropping this guard removes the runtime key from [`ACTIVE_RAW_SCOPES`], including while
/// unwinding from a panic, so a panicked closure cannot leave the runtime marked active on this
/// thread.
pub(crate) struct ActiveRawScope {
    key: usize,
}

impl ActiveRawScope {
    /// Mark `key` as active in a raw scope on this thread, failing fast if already active.
    pub(crate) fn enter(key: usize, op: &'static str) -> crate::Result<Self> {
        check_not_in_raw_scope(key, op)?;
        ACTIVE_RAW_SCOPES.with(|active| active.borrow_mut().push(key));
        Ok(Self { key })
    }

    /// Whether `key` currently has an active raw scope on this thread.
    pub(crate) fn is_active(key: usize) -> bool {
        ACTIVE_RAW_SCOPES.with(|active| active.borrow().contains(&key))
    }
}

impl Drop for ActiveRawScope {
    fn drop(&mut self) {
        ACTIVE_RAW_SCOPES.with(|active| {
            let mut active = active.borrow_mut();
            if let Some(position) = active.iter().rposition(|entry| *entry == self.key) {
                active.remove(position);
            }
        });
    }
}

/// Fail fast when `key` already has an active raw scope on the current thread.
pub(crate) fn check_not_in_raw_scope(key: usize, op: &'static str) -> crate::Result<()> {
    if ActiveRawScope::is_active(key) {
        return Err(crate::Error::runtime_state(
            op,
            "called from inside a raw scope on the same thread; it would deadlock on the \
             non-reentrant runtime lock",
        ));
    }
    Ok(())
}

/// Default bound on the retained download staging: 8 MiB.
///
/// Pinning costs about 1.9 ms, so the buffer is kept — but it is page-locked memory the allocator
/// cannot reclaim. 8 MiB covers the readbacks this path exists for (solver `info` words, norms,
/// ranks, a 1024x1024 f64 matrix) with room to spare; a larger download stages through a temporary
/// buffer and leaves nothing resident. Raise it with
/// [`CudaRuntime::set_pinned_staging_limit_bytes`] when large downloads repeat.
pub const DEFAULT_PINNED_STAGING_LIMIT_BYTES: usize = 8 * 1024 * 1024;

/// What a runtime's download staging retains, and the bound it retains it under.
///
/// # Examples
///
/// ```
/// # fn main() -> Result<(), tenferro_gpu::cuda::CudaEngineError> {
/// use tenferro_gpu::cuda::{gpu_available, CudaDeviceId, CudaRuntime};
///
/// # if gpu_available() {
/// let runtime = CudaRuntime::new(CudaDeviceId::from_ordinal(0))?;
/// let stats = runtime.pinned_staging_stats();
/// if stats.retained_bytes > stats.limit_bytes {
///     runtime.clear_pinned_staging();
/// }
/// println!("{stats:?}");
/// # }
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PinnedStagingStats {
    /// Bytes the cached staging buffer holds right now.
    pub retained_bytes: usize,
    /// Pinned host allocations this runtime made for staging, cumulative: the first download, each
    /// later growth, and each temporary buffer used above the bound or re-pinned after a clear.
    pub allocations: u64,
    /// Largest download whose staging is retained.
    pub limit_bytes: usize,
}

/// State shared by every handle to one runtime.
pub(crate) struct CudaRuntimeState {
    /// Pinned host staging reused by explicit downloads. Allocating and freeing one per download
    /// cost far more than the copy (a 4-byte `cuMemHostAlloc` measured 1.9 ms beside a 19 us
    /// device-to-host copy), so one buffer lives here and grows on demand.
    pub(crate) pinned_staging: Mutex<Option<crate::cuda::raw::PinnedStaging>>,
    /// What that buffer retains, the bound it retains it under, and how many pinned allocations
    /// this runtime made for staging.
    pub(crate) pinned_staging_accounting: crate::cuda::raw::StagingAccounting,

    /// The execution owner. Explicit transfers take this lock for one admission;
    /// numerical submission borrows it mutably through the engine. Held in `ManuallyDrop` so
    /// [`CudaRuntimeState::drop`] drops it (and invokes `Domain::drop` /
    /// `DeviceAllocator::close` before destroying the stream) only after `synchronize()` proves
    /// the stream drained, and leaks it otherwise.
    pub(crate) runtime: std::mem::ManuallyDrop<Mutex<t4a_cuda_runtime::Runtime>>,
    /// The coalescing VMM caching allocator (`t4a_cuda_runtime::CachingAllocator`), `Some` under
    /// the default `vmm` allocator when the device supports VMM (#3030); `None` under
    /// `TENFERRO_CUDA_ALLOCATOR=pool` or when a device without VMM support fell back to
    /// `CUmemoryPool`. [`CudaRuntimeState::drop`] drops `runtime` on the proved-drain path before
    /// this handle drops, and leaks both `runtime` and this handle when drain is unproven.
    pub(crate) caching_allocator: Option<Arc<t4a_cuda_runtime::CachingAllocator>>,
    pub(crate) device_id: CudaDeviceId,
    pub(crate) device_info: CudaDeviceInfo,
    pub(crate) allocation_domain: AllocationDomainId,
    /// Allocation identities shared by overlapping imports of one foreign allocation (#2815).
    pub(crate) foreign_identities:
        Mutex<super::dlpack::ForeignIdentities<t4a_cuda_runtime::ForeignBorrowRecord>>,
    pub(crate) identity: CudaRuntimeIdentity,
    /// The allocation pool's retention budget this runtime opened with, in bytes.
    pub(crate) pool_release_threshold: usize,
    /// Handles dropped while their work was still queued. The runtime's retirement
    /// already owns the staging; this queue owns only the caller's packages (a pinned
    /// source, a tensor handle) until their completion is observed.
    pub(crate) detached: Mutex<Vec<Detached>>,
    /// Completion checkpoints recorded on this runtime's stream, per node of a scheduled run or
    /// by a transfer. A coalesced run records none: submission order is its order (#2396).
    pub(crate) completion_checkpoints: std::sync::atomic::AtomicU64,
    /// Stream barriers this runtime ran, whoever asked: a download or a caller's explicit
    /// synchronize.
    pub(crate) stream_waits: std::sync::atomic::AtomicU64,
    /// Host-to-device copies this runtime admitted, by any upload path (#2701).
    pub(crate) host_uploads: std::sync::atomic::AtomicU64,
    /// Per-runtime loaded-module cache for foreign CUDA sources compiled through
    /// [`Session::module`](super::raw::Session::module), sharing this runtime's persistent
    /// artifact directory and bound (#3036). Stored behind its own lock so a raw scope (which
    /// holds `runtime`) can compile and load modules without deadlocking.
    pub(crate) foreign_modules: Mutex<
        super::foreign_module::ForeignModuleCache<
            super::foreign_module::LoadedCuModule,
            super::foreign_module::CachedCuFunction,
        >,
    >,
}

/// One intentionally detached package retained until its completion is observed.
///
/// Dropping a pending handle, a publication download or a publication moves the package
/// here through [`CudaRuntime::detach`]; this is the provider-private side of the
/// documented detachment contract, not a transfer discard. A package whose submission
/// failed after it was enqueued is retained here without a completion handle and is only
/// released by an explicit successful stream synchronisation (or runtime teardown after
/// one), never by a poll that cannot prove completion.
pub(crate) struct Detached {
    /// The caller's package: the queued copy still reads or writes it, so it stays owned
    /// here until the completion below proves the work done.
    #[allow(dead_code)]
    pub(crate) keepalive: Box<dyn std::any::Any + Send>,
    /// The copy's completion, or `None` when submission failed after enqueueing and no
    /// completion event could be recorded.
    pub(crate) completion: Option<t4a_cuda_runtime::Completion>,
}

impl Detached {
    /// Whether this package is proven complete and may be released.
    ///
    /// Without a completion event only an explicit successful stream synchronisation
    /// (`stream_synchronized`) proves the queued copy finished.
    pub(crate) fn release_after(&mut self, stream_synchronized: bool) -> bool {
        match self.completion.as_mut() {
            Some(completion) => matches!(completion.poll(), Ok(Some(()))),
            None => stream_synchronized,
        }
    }
}

/// The runtime configuration this build opens with.
///
/// The artifact directory, its bound and the allocation pool's retention budget are read from
/// the environment on every open: `TENFERRO_CUDA_ARTIFACT_CACHE`,
/// `TENFERRO_CUDA_ARTIFACT_CACHE_MIB` and `TENFERRO_CUDA_POOL_RELEASE_MIB`.
///
/// `TENFERRO_CUDA_ARTIFACT_CACHE` names the directory that persists compiled kernel images, so a
/// later process reads them back instead of paying NVRTC again: a whole module is about 8 s per
/// process on an A100, and a warm read is a few milliseconds. The value wins over the default;
/// `none`, `off` and `memory` select the in-memory cache only; unset selects
/// `$XDG_CACHE_HOME/tenferro/t4a-cuda-artifacts`, else `$HOME/.cache/tenferro/t4a-cuda-artifacts`
/// (`%LOCALAPPDATA%\tenferro\t4a-cuda-artifacts` on Windows), and falls back to the in-memory
/// cache when no absolute per-user root is set or the directory cannot be created. A newly created
/// directory is mode 0700 on Unix.
///
/// The directory is bounded, never unlimited: at most [`artifact_cache_max_bytes`] bytes of
/// images, 256 MiB unless `TENFERRO_CUDA_ARTIFACT_CACHE_MIB` says otherwise. Publishing past the
/// bound removes the least recently used images first, best effort: a removal that fails is
/// dropped, so the directory can stay above its bound. [`CudaRuntime::artifact_dir_evictions`]
/// counts what was actually removed, and [`CudaRuntime::artifact_dir_stats`] and
/// [`CudaRuntime::clear_artifact_dir`] read and empty it.
///
/// `TENFERRO_CUDA_POOL_RELEASE_MIB` overrides the allocation pool's retention budget, the idle
/// device memory the pool keeps mapped instead of handing back to the driver. See
/// [`pool_release_threshold_bytes`]. Only `CUmemoryPool` has that budget: under the `vmm` caching
/// allocator the variable is ignored, and [`CudaRuntime::new`] says so once per process.
fn default_config(total_memory_bytes: u64) -> t4a_cuda_runtime::Config {
    let artifact_cache_dir = artifact_cache_dir(
        std::env::var_os("TENFERRO_CUDA_ARTIFACT_CACHE").as_deref(),
        |name| std::env::var_os(name),
    )
    .and_then(usable_artifact_cache_dir);
    t4a_cuda_runtime::Config {
        artifact_cache_dir,
        pool_release_threshold: pool_release_threshold_bytes(total_memory_bytes),
        ..t4a_cuda_runtime::Config::default()
    }
}

/// Open a bare runtime on `device_id` with the configuration and allocator that the environment
/// selects, as [`CudaRuntime::new`] does. The engine of `cuda::one_route` owns it alone.
pub(super) fn open_configured(
    device_id: CudaDeviceId,
) -> Result<
    (
        t4a_cuda_runtime::Runtime,
        Option<Arc<t4a_cuda_runtime::CachingAllocator>>,
        super::CudaComputeCapability,
    ),
    CudaDeviceError,
> {
    crate::cuda::device_record::record_device_open(device_id.ordinal());
    let choice = crate::cuda::vmm::configured_choice(device_id)?;
    let devices = crate::cuda::cuda_devices()?;
    let Some(info) = devices.iter().find(|info| info.id() == device_id) else {
        return Err(CudaDeviceError::Unavailable {
            requested: device_id,
            discovered: devices.into_boxed_slice(),
        });
    };
    let config = default_config(info.total_memory_bytes());
    let (mut runtime, allocator) = crate::cuda::vmm::open_runtime(device_id, config, choice)?;
    apply_artifact_cache_bound(&mut runtime, |name| std::env::var_os(name));
    Ok((runtime, allocator, info.compute_capability()))
}

/// The environment variable that overrides the allocation pool's retention budget, in MiB.
const POOL_RELEASE_ENV: &str = "TENFERRO_CUDA_POOL_RELEASE_MIB";
/// The least idle device memory the pool keeps mapped, whatever the device size.
const MIN_POOL_RELEASE_BYTES: usize = 256 << 20;
/// The ceiling an explicit `TENFERRO_CUDA_POOL_RELEASE_MIB` keeps on a device smaller than it, or
/// of unknown size. A larger device bounds the override by its own memory instead. (This was the
/// default budget's clamp before #2777; the default is no longer clamped.)
const OVERRIDE_MIN_CEILING_BYTES: usize = 4 << 30;
/// The default budget is `POOL_RELEASE_SHARE_NUM / POOL_RELEASE_SHARE_DEN` of the device's total
/// memory: 90 %, with no absolute clamp (#2706, #2777).
const POOL_RELEASE_SHARE_NUM: u128 = 9;
const POOL_RELEASE_SHARE_DEN: u128 = 10;

/// Idle device memory the allocation pool keeps mapped instead of returning to the driver.
///
/// The driver's own default is a fixed 256 MiB, which is smaller than the working set of a single
/// large operation: an eager 3072^3 f64 matmul holds about 430 MiB of 72 MiB buffers, so every
/// call's output allocation missed the pool and re-mapped its pages — 864 us of
/// `cuMemAllocFromPoolAsync` per call, 87 of 87 calls on the A100 host, reproducing in plain CUDA
/// once six buffers are live (#2381). A budget scaled to the device keeps those pages.
///
/// `TENFERRO_CUDA_POOL_RELEASE_MIB` overrides the result, in MiB. An explicit value keeps the
/// 256 MiB floor, and its ceiling is the device's memory (4 GiB on a smaller device or one of
/// unknown size). A working set of multi-GiB buffers needs
/// that: with a smaller budget, each synchronisation hands the idle buffers back and the next large
/// allocation maps them again (#2706). The budget is a ceiling on retained *idle* memory, not a
/// reservation: nothing is allocated before it is needed.
///
/// **Memory cost (#2777).** The default is 90 % of the device's total memory. Measured on an A100
/// 80 GB, the lower default budget idled 1.26 s of a 5.04 s run (25 %); a 90 % ceiling leaves
/// 0.04 s. The price is resident memory: a process can hold 51–65 GiB of an 80 GiB card between
/// runs. The budget is a retention ceiling with no trim-and-retry on allocation failure, so a caller
/// that shares the device sets `TENFERRO_CUDA_POOL_RELEASE_MIB` lower, or calls
/// [`CudaRuntime::trim_pool`] before a large allocation.
///
/// All of this is `CUmemoryPool`'s. The default `vmm` caching allocator has no retention budget:
/// it keeps what it frees until one of its own allocations fails or [`CudaRuntime::trim_pool`]
/// empties it. Under `vmm` the budget is stored and inert, and [`CudaRuntime::new`] warns once per
/// process when the variable sets it (#3030).
fn pool_release_threshold_bytes(total_memory_bytes: u64) -> usize {
    pool_release_threshold_from(pool_release_override_mib(), total_memory_bytes)
}

/// `TENFERRO_CUDA_POOL_RELEASE_MIB` in MiB, or `None` when it is unset or not a whole number.
fn pool_release_override_mib() -> Option<u64> {
    std::env::var(POOL_RELEASE_ENV)
        .ok()
        .and_then(|value| value.trim().parse::<u64>().ok())
}

/// Invoke `emit_warning` with the budget, at most once through `warning_once`, when a runtime
/// that opened the `vmm` caching allocator (`uses_caching_allocator`) was given an explicit budget
/// (`override_mib`, as [`pool_release_override_mib`] parses it) that it has no use for. Under
/// `CUmemoryPool`, including a device without VMM support that fell back to it, the budget
/// applies and nothing is emitted.
fn warn_once_if_pool_release_ignored(
    uses_caching_allocator: bool,
    override_mib: Option<u64>,
    warning_once: &std::sync::Once,
    emit_warning: impl FnOnce(u64),
) {
    if let (true, Some(mib)) = (uses_caching_allocator, override_mib) {
        warning_once.call_once(|| emit_warning(mib));
    }
}

/// Write the warning that the `vmm` caching allocator ignores `TENFERRO_CUDA_POOL_RELEASE_MIB`
/// (set to `mib`) to `sink`.
fn write_pool_release_ignored_warning(sink: &mut impl std::io::Write, mib: u64) {
    write_best_effort_warning(
        sink,
        format_args!(
            "tenferro-gpu: {POOL_RELEASE_ENV}={mib} is ignored, because the vmm caching allocator \
             has no idle-memory budget; {}=pool selects the CUmemoryPool allocator, which \
             honours it",
            crate::cuda::vmm::ALLOCATOR_ENV,
        ),
    );
}

/// One warning per process, however many runtimes open under `vmm` with a budget set.
static POOL_RELEASE_IGNORED_WARNING: std::sync::Once = std::sync::Once::new();

/// [`pool_release_threshold_bytes`] with the environment's override supplied explicitly.
fn pool_release_threshold_from(override_mib: Option<u64>, total_memory_bytes: u64) -> usize {
    if let Some(mib) = override_mib {
        // The caller sized this budget for its own working set, so only the device bounds it. A
        // device smaller than the default ceiling, or of unknown size, keeps that ceiling.
        let ceiling = usize::try_from(total_memory_bytes)
            .unwrap_or(usize::MAX)
            .max(OVERRIDE_MIN_CEILING_BYTES);
        return usize::try_from(mib.saturating_mul(1 << 20))
            .unwrap_or(usize::MAX)
            .clamp(MIN_POOL_RELEASE_BYTES, ceiling);
    }
    let share = u128::from(total_memory_bytes) * POOL_RELEASE_SHARE_NUM / POOL_RELEASE_SHARE_DEN;
    usize::try_from(share)
        .unwrap_or(usize::MAX)
        .max(MIN_POOL_RELEASE_BYTES)
}

/// The bound on the persistent artifact directory, in bytes.
///
/// `TENFERRO_CUDA_ARTIFACT_CACHE_MIB` (`value`) sets it in MiB. `0` is a bound like any other, not
/// a read-only mode: the runtime applies a bound through
/// [`t4a_cuda_runtime::Runtime::set_artifact_dir_max_bytes`], which trims the directory as it
/// records the bound. That trim is best effort — a removal that fails is dropped — so `0` stops
/// new images being published and does not guarantee the directory is empty; an image a failed
/// trim left behind is still served. A process that wants no persistent directory asks for that
/// with `TENFERRO_CUDA_ARTIFACT_CACHE=none`. Unset, or a value that is not a whole number of MiB,
/// keeps [`t4a_cuda_runtime::DEFAULT_ARTIFACT_DIR_BYTES`] (256 MiB, the in-memory artifact
/// budget): there is no spelling of "unlimited".
fn artifact_cache_max_bytes(value: Option<&std::ffi::OsStr>) -> u64 {
    value
        .and_then(std::ffi::OsStr::to_str)
        .and_then(|value| value.trim().parse::<u64>().ok())
        .map_or(t4a_cuda_runtime::DEFAULT_ARTIFACT_DIR_BYTES, |mib| {
            mib.saturating_mul(1 << 20)
        })
}

/// The one operation opening a runtime performs on its artifact cache.
///
/// The cache lives behind a device, so the open applies the bound through this trait and a test
/// drives a fake instead: a compile of the decision alone would not show that it is applied.
trait ArtifactDirBound {
    fn set_artifact_dir_max_bytes(&mut self, max_bytes: u64);
}

impl ArtifactDirBound for t4a_cuda_runtime::Runtime {
    fn set_artifact_dir_max_bytes(&mut self, max_bytes: u64) {
        // The dependency's own method, not this trait's: no recursion.
        t4a_cuda_runtime::Runtime::set_artifact_dir_max_bytes(self, max_bytes);
    }
}

impl ArtifactDirBound for CudaRuntime {
    fn set_artifact_dir_max_bytes(&mut self, max_bytes: u64) {
        self.submit().set_artifact_dir_max_bytes(max_bytes);
        self.inner
            .foreign_modules
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .set_dir_max_bytes(max_bytes);
    }
}

/// Apply `TENFERRO_CUDA_ARTIFACT_CACHE_MIB` to `cache`, the open's only cache mutation.
fn apply_artifact_cache_bound(
    cache: &mut dyn ArtifactDirBound,
    read: impl Fn(&str) -> Option<std::ffi::OsString>,
) {
    cache.set_artifact_dir_max_bytes(artifact_cache_max_bytes(
        read("TENFERRO_CUDA_ARTIFACT_CACHE_MIB").as_deref(),
    ));
}

/// `tenferro`'s directory under the user's cache root, which holds compiled kernel images.
const ARTIFACT_CACHE_PATH: &str = "tenferro/t4a-cuda-artifacts";

/// The persistent artifact directory the environment selects, or `None` for memory only.
///
/// `read` supplies the environment so the fallback chain is testable without one.
fn artifact_cache_dir(
    value: Option<&std::ffi::OsStr>,
    read: impl Fn(&str) -> Option<std::ffi::OsString>,
) -> Option<std::path::PathBuf> {
    if let Some(value) = value {
        return match value.to_str() {
            Some(value) => {
                let value = value.trim();
                if value.is_empty() || matches!(value, "none" | "off" | "memory") {
                    None
                } else {
                    Some(std::path::PathBuf::from(value))
                }
            }
            // Not UTF-8, so it cannot be one of the tokens: it names a directory as it is.
            None => Some(std::path::PathBuf::from(value)),
        };
    }
    cache_root(read).map(|root| root.join(ARTIFACT_CACHE_PATH))
}

/// This user's cache root.
///
/// `$XDG_CACHE_HOME` when it is absolute, else `$HOME/.cache`; a relative `XDG_CACHE_HOME` is
/// ignored, as the specification requires, so the cache location never depends on the working
/// directory. Windows has no XDG and uses `%LOCALAPPDATA%`, which is already a per-user root.
fn cache_root(read: impl Fn(&str) -> Option<std::ffi::OsString>) -> Option<std::path::PathBuf> {
    let root = |name: &str| {
        read(name)
            .filter(|value| !value.is_empty())
            .map(std::path::PathBuf::from)
            .filter(|dir| dir.is_absolute())
    };
    if cfg!(windows) {
        return root("LOCALAPPDATA");
    }
    root("XDG_CACHE_HOME").or_else(|| root("HOME").map(|home| home.join(".cache")))
}

/// The same directory, once this process has created it or found it present.
///
/// A home it cannot create the directory under degrades to the in-memory cache with one warning,
/// never to a failed operation, so nothing here returns an error into the launch path.
fn usable_artifact_cache_dir(dir: std::path::PathBuf) -> Option<std::path::PathBuf> {
    match create_private_dir(&dir) {
        Ok(()) => Some(dir),
        Err(error) => {
            ARTIFACT_CACHE_WARNING.call_once(|| {
                write_best_effort_warning(
                    &mut std::io::stderr(),
                    format_args!(
                        "tenferro-gpu: cannot create the artifact cache directory {}: {error}; \
                         compiled kernels stay in memory for this process",
                        dir.display()
                    ),
                );
            });
            None
        }
    }
}

/// Write one warning line to `sink`, dropping it if the write fails.
///
/// `eprintln!` panics when stderr is closed, and a diagnostic on a best-effort path must never
/// turn into a panic in the library.
pub(crate) fn write_best_effort_warning(
    sink: &mut impl std::io::Write,
    message: std::fmt::Arguments<'_>,
) {
    drop(writeln!(sink, "{message}"));
}

/// One warning per process, however many runtimes open against an unusable directory.
static ARTIFACT_CACHE_WARNING: std::sync::Once = std::sync::Once::new();

/// Create `dir` and any missing parent. A directory this creates is mode 0700 on Unix; an existing
/// one keeps its own mode, so a shared read-only cache stays readable and its writes stay dropped.
fn create_private_dir(dir: &std::path::Path) -> std::io::Result<()> {
    let mut builder = std::fs::DirBuilder::new();
    builder.recursive(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        builder.mode(0o700);
    }
    builder.create(dir)
}

/// A cheap, cloneable handle to one opened CUDA runtime.
///
/// The handle carries no submission authority of its own: explicit host transfers
/// take the runtime's submission lock for the duration of one admission, and
/// numerical submission belongs to the [`CudaEngine`](super::CudaEngine) that owns
/// the same state.
#[derive(Clone)]
pub struct CudaRuntime {
    pub(crate) inner: Arc<CudaRuntimeState>,
}

impl CudaRuntime {
    /// Open the CUDA runtime on `device_id` with the default configuration.
    ///
    /// The default configuration reads `TENFERRO_CUDA_POOL_RELEASE_MIB`, which only the
    /// `CUmemoryPool` allocator uses. When it is set and the runtime opens the `vmm` caching
    /// allocator, the first such open in the process prints one warning to stderr.
    ///
    /// # Errors
    ///
    /// [`CudaDeviceError`] when `TENFERRO_CUDA_ALLOCATOR` is invalid, the device is unknown, or
    /// the driver cannot open it.
    #[doc(hidden)]
    pub fn new(device_id: CudaDeviceId) -> Result<CudaRuntime, CudaDeviceError> {
        // Before discovery, so a host without a device records the attempt (#3166).
        crate::cuda::device_record::record_device_open(device_id.ordinal());
        let choice = crate::cuda::vmm::configured_choice(device_id)?;
        let total_memory = crate::cuda::cuda_devices()?
            .iter()
            .find(|info| info.id() == device_id)
            .map(crate::cuda::CudaDeviceInfo::total_memory_bytes)
            .unwrap_or(0);
        let mut runtime = Self::with_allocator(device_id, default_config(total_memory), choice)?;
        apply_artifact_cache_bound(&mut runtime, |name| std::env::var_os(name));
        warn_once_if_pool_release_ignored(
            runtime.inner.caching_allocator.is_some(),
            pool_release_override_mib(),
            &POOL_RELEASE_IGNORED_WARNING,
            |mib| write_pool_release_ignored_warning(&mut std::io::stderr(), mib),
        );
        Ok(runtime)
    }

    /// Open the CUDA runtime on `device_id` with an explicit configuration.
    ///
    /// The configuration bounds the runtime's staging chunk and pending budget, which is
    /// what a caller uses to force chunked transfers.
    ///
    /// # Errors
    ///
    /// [`CudaDeviceError`] when `TENFERRO_CUDA_ALLOCATOR` is invalid, the device is unknown, the
    /// configuration is invalid, or the driver cannot open the device.
    #[doc(hidden)]
    pub fn with_config(
        device_id: CudaDeviceId,
        config: t4a_cuda_runtime::Config,
    ) -> Result<CudaRuntime, CudaDeviceError> {
        crate::cuda::device_record::record_device_open(device_id.ordinal());
        let choice = crate::cuda::vmm::configured_choice(device_id)?;
        Self::with_allocator(device_id, config, choice)
    }

    /// [`CudaRuntime::with_config`] with the allocator choice (`AllocatorChoice::Default` for the
    /// default `vmm`-with-fallback path, `AllocatorChoice::Vmm` to require
    /// `t4a_cuda_runtime::CachingAllocator`, or `AllocatorChoice::Pool` for `CUmemoryPool`)
    /// supplied explicitly instead of read from `TENFERRO_CUDA_ALLOCATOR`.
    pub(crate) fn with_allocator(
        device_id: CudaDeviceId,
        config: t4a_cuda_runtime::Config,
        allocator: crate::cuda::vmm::AllocatorChoice,
    ) -> Result<CudaRuntime, CudaDeviceError> {
        // Every CudaRuntime constructor passes here; `new`/`with_config` record first, as
        // their discovery can fail before this point.
        crate::cuda::device_record::record_device_open(device_id.ordinal());
        let devices = crate::cuda::cuda_devices()?;
        let info = devices
            .iter()
            .find(|info| info.id() == device_id)
            .cloned()
            .ok_or_else(|| CudaDeviceError::Unavailable {
                requested: device_id,
                discovered: devices.into_boxed_slice(),
            })?;
        let pool_release_threshold = config.pool_release_threshold;
        let foreign_cache_dir = config.artifact_cache_dir.clone();
        let foreign_module_entries = config.module_cache_entries;
        let foreign_module_bytes = config.module_cache_bytes;
        let (runtime, caching_allocator) =
            crate::cuda::vmm::open_runtime(device_id, config, allocator)?;
        Ok(CudaRuntime {
            inner: Arc::new(CudaRuntimeState {
                runtime: std::mem::ManuallyDrop::new(Mutex::new(runtime)),
                caching_allocator,
                device_id,
                device_info: info,
                allocation_domain: AllocationDomainId::fresh(),
                foreign_identities: Mutex::default(),
                pool_release_threshold,
                identity: CudaRuntimeIdentity::fresh(),
                detached: Mutex::new(Vec::new()),
                stream_waits: std::sync::atomic::AtomicU64::new(0),
                host_uploads: std::sync::atomic::AtomicU64::new(0),
                completion_checkpoints: std::sync::atomic::AtomicU64::new(0),
                pinned_staging: Mutex::new(None),
                pinned_staging_accounting: crate::cuda::raw::StagingAccounting::new(
                    DEFAULT_PINNED_STAGING_LIMIT_BYTES,
                ),
                foreign_modules: Mutex::new(super::foreign_module::ForeignModuleCache::new(
                    foreign_cache_dir,
                    t4a_cuda_runtime::DEFAULT_ARTIFACT_DIR_BYTES,
                    foreign_module_entries,
                    foreign_module_bytes,
                )),
            }),
        })
    }

    /// The device this runtime owns.
    pub fn device_id(&self) -> CudaDeviceId {
        self.inner.device_id
    }

    /// The device metadata this runtime was opened with.
    #[doc(hidden)]
    pub fn device_info(&self) -> &CudaDeviceInfo {
        &self.inner.device_info
    }

    /// The ordinal of the owning device.
    #[doc(hidden)]
    pub fn device_ordinal(&self) -> usize {
        self.inner.device_id.ordinal() as usize
    }

    /// The identity of this runtime; distinct for every opened runtime.
    #[doc(hidden)]
    pub(crate) fn identity(&self) -> &CudaRuntimeIdentity {
        &self.inner.identity
    }

    /// The shared-allocation domain every buffer of this runtime belongs to.
    pub fn allocation_domain_id(&self) -> AllocationDomainId {
        self.inner.allocation_domain
    }

    /// NVRTC compilation attempts this runtime's artifact cache performed.
    pub fn compile_attempts(&self) -> u64 {
        let foreign = self
            .inner
            .foreign_modules
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .counters()
            .compile_attempts;
        self.submit().compile_attempts() + foreign
    }

    /// Module loads this runtime performed.
    pub fn module_loads(&self) -> u64 {
        let foreign = self
            .inner
            .foreign_modules
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .counters()
            .module_loads;
        self.submit().module_loads() + foreign
    }

    /// Artifact-cache hits this runtime served.
    pub fn artifact_cache_hits(&self) -> u64 {
        let foreign = self
            .inner
            .foreign_modules
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .counters()
            .artifact_cache_hits;
        self.submit().artifact_cache_hits() + foreign
    }

    /// Images and bytes in the persistent artifact directory; empty for an in-memory cache.
    ///
    /// # Errors
    ///
    /// The [`std::io::Error`] from listing a directory that exists but cannot be read, such as
    /// `ErrorKind::PermissionDenied`. A directory that does not exist yet is not an error; it
    /// reports zero entries.
    pub fn artifact_dir_stats(&self) -> std::io::Result<t4a_cuda_runtime::ArtifactDirStats> {
        self.submit().artifact_dir_stats()
    }

    /// The bound on the persistent artifact directory, in bytes.
    pub fn artifact_dir_max_bytes(&self) -> u64 {
        self.submit().artifact_dir_max_bytes()
    }

    /// Remove every compiled image from the persistent artifact directory and return what went.
    ///
    /// Images already loaded by this process stay usable; only later processes recompile.
    ///
    /// # Errors
    ///
    /// The [`std::io::Error`] from listing the directory or removing an entry, such as
    /// `ErrorKind::PermissionDenied` on a read-only cache. An entry another process removed
    /// first (`ErrorKind::NotFound`) is not an error.
    pub fn clear_artifact_dir(&self) -> std::io::Result<t4a_cuda_runtime::ArtifactDirStats> {
        self.submit().clear_artifact_dir()
    }

    /// Images this runtime actually removed from the persistent artifact directory to stay within
    /// its bound, least recently used first.
    ///
    /// Trimming is best effort, so a removal that failed is not counted here and the directory can
    /// stay above its bound; [`CudaRuntime::artifact_dir_stats`] reports what is really there.
    pub fn artifact_dir_evictions(&self) -> u64 {
        let foreign = self
            .inner
            .foreign_modules
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .counters()
            .dir_evictions;
        self.submit().artifact_dir_evictions() + foreign
    }

    /// Per-runtime address key shared by thread-local raw-scope tracking.
    fn raw_scope_key(&self) -> usize {
        Arc::as_ptr(&self.inner) as usize
    }

    /// Run `closure` inside a raw scope on this runtime's stream, under the submission
    /// lock.
    ///
    /// Marks this runtime as active in a raw scope on the current thread for the closure's
    /// duration so re-entrant raw-scope entry or [`CudaRuntime::stats`] fails fast with
    /// [`crate::Error::RuntimeState`] instead of deadlocking on the non-reentrant submission
    /// lock.
    ///
    /// # Safety
    ///
    /// As [`crate::Runtime::with_raw`](t4a_cuda_runtime::Runtime::with_raw): the closure
    /// must use this runtime's stream, keep its enqueues within the registered resources
    /// and obey each kernel's or vendor library's contract.
    pub(crate) unsafe fn with_raw_locked<R>(
        &self,
        resources: Vec<t4a_cuda_runtime::RawResource<'_>>,
        closure: impl FnOnce(t4a_cuda_runtime::RawScope<'_>) -> R,
    ) -> crate::Result<R> {
        let _active = ActiveRawScope::enter(self.raw_scope_key(), "cuda raw scope")?;
        let mut guard = self.submit();
        // SAFETY: forwarded to the caller's contract.
        unsafe { guard.with_raw(resources, closure) }
            .map_err(|error| crate::cuda::error::runtime_source("cuda raw scope", error))
    }

    /// Run `f` with this runtime's CUDA context current, for a vendor call that only sets up state
    /// (a cuFFT or cuSOLVER plan) and enqueues nothing.
    ///
    /// # Errors
    ///
    /// [`crate::Error::RuntimeStateSource`] when the runtime cannot activate the context, and the
    /// closure's own error otherwise.
    pub fn with_current_context<R>(
        &self,
        op: &'static str,
        f: impl FnOnce() -> R,
    ) -> crate::Result<R> {
        // The scope holds the runtime's submission lock, so a nested call would deadlock on it (a
        // cuFFT plan's rollback runs inside the same context). Nesting is tracked per thread:
        // inside an activated context the closure simply runs, and the level is popped when this
        // call leaves, panic included.
        let activation = ActivatedContext::enter(self);
        if activation.nested {
            return Ok(f());
        }
        // SAFETY: the scope activates this runtime's context for the closure's duration; it declares
        // no resources, so nothing is registered against the closure's work.
        unsafe { self.with_raw_locked(Vec::new(), |_scope| f()) }
            .map_err(|error| crate::cuda::error::runtime_source(op, error))
    }

    /// Resource counters of this runtime.
    ///
    /// The snapshot is the runtime's own: live and pooled device bytes, pending
    /// host/module bytes, retirement records and the transfer counters. The
    /// compatibility package adds its detached-handle count beside them
    /// ([`CudaRuntime::pending_transfer_retirements`]).
    ///
    /// # Errors
    ///
    /// [`crate::Error::RuntimeState`] when called from inside an active raw scope of this
    /// runtime on the same thread, where acquiring the non-reentrant runtime submission lock
    /// would deadlock.
    #[doc(hidden)]
    pub fn stats(&self) -> crate::Result<t4a_cuda_runtime::Stats> {
        check_not_in_raw_scope(self.raw_scope_key(), "cuda stats")?;
        let stats = self.submit().stats();
        self.retire_detached();
        Ok(stats)
    }

    /// Copy `value` from `self` into a fresh allocation of `destination`.
    ///
    /// The copy is ordered on both runtimes' streams: the producer may be dropped and
    /// the value reused immediately, and a later read on the destination stream observes
    /// the copied bytes without a host wait.
    ///
    /// # Errors
    ///
    /// A typed refusal when the two handles are the same runtime, when `value` is not a
    /// CUDA allocation of this runtime, or when the driver cannot admit the copy.
    #[doc(hidden)]
    pub fn copy_to(
        &self,
        destination: &CudaRuntime,
        value: &tenferro_tensor::Tensor,
    ) -> crate::Result<tenferro_tensor::Tensor> {
        use tenferro_tensor::{Complex32, Complex64, DType, TensorScalar, TypedTensor};

        if self.identity() == destination.identity() {
            return Err(crate::Error::runtime_state(
                "cuda copy",
                "the source and destination runtimes are the same",
            ));
        }
        let storage = super::pending::cuda_storage(value).ok_or_else(|| {
            crate::Error::runtime_state("cuda copy", "expected a CUDA allocation")
        })?;
        if storage.device_ordinal() != self.device_ordinal() {
            return Err(crate::Error::runtime_state(
                "cuda copy",
                "the value belongs to another runtime",
            ));
        }

        // Both runtimes participate in admission. Take their submission locks in a
        // stable order (by allocation domain) so two opposing copies cannot invert them,
        // while the copy direction stays source -> destination in both branches.
        let source_is_lower = self.inner.allocation_domain < destination.inner.allocation_domain;
        let (buffer, _completion) = if source_is_lower {
            let mut source_guard = self.submit();
            let mut destination_guard = destination.submit();
            let (buffer, completion, _route) = destination_guard
                .copy_between(&mut source_guard, storage.allocation())
                .map_err(|error| crate::cuda::error::runtime_source("cuda copy", error))?;
            (buffer, completion)
        } else {
            let mut destination_guard = destination.submit();
            let mut source_guard = self.submit();
            let (buffer, completion, _route) = destination_guard
                .copy_between(&mut source_guard, storage.allocation())
                .map_err(|error| crate::cuda::error::runtime_source("cuda copy", error))?;
            (buffer, completion)
        };
        fn rebuild<T: TensorScalar + Send + Sync + 'static>(
            value: &tenferro_tensor::Tensor,
            buffer: t4a_cuda_runtime::Buffer,
            destination: &CudaRuntime,
        ) -> crate::Result<tenferro_tensor::Tensor> {
            let typed: &TypedTensor<T> = value.as_typed::<T>().ok_or_else(|| {
                crate::Error::runtime_state("cuda copy", "expected a preset scalar")
            })?;
            let storage = super::storage::fresh_storage(destination, buffer);
            TypedTensor::<T>::from_buffer_col_major(
                typed.shape().to_vec(),
                tenferro_tensor::StorageBuffer::Backend(Box::new(storage)),
                super::transfer::placement(destination),
            )
            .map(tenferro_tensor::Tensor::from_typed)
        }
        match value.dtype() {
            DType::F64 => rebuild::<f64>(value, buffer, destination),
            DType::F32 => rebuild::<f32>(value, buffer, destination),
            DType::I32 => rebuild::<i32>(value, buffer, destination),
            DType::I64 => rebuild::<i64>(value, buffer, destination),
            DType::C32 => rebuild::<Complex32>(value, buffer, destination),
            DType::C64 => rebuild::<Complex64>(value, buffer, destination),
            DType::Bool | DType::External(_) => Err(crate::Error::unsupported(
                "cuda copy",
                "the transfer route does not serve this dtype",
            )),
        }
    }

    /// Read a runtime allocation back into a byte vector.
    ///
    /// # Errors
    ///
    /// [`cuda::CudaDeviceError::Initialization`] when the copy cannot be admitted or
    /// completed.
    ///
    /// [`cuda::CudaDeviceError::Initialization`]: crate::cuda::CudaDeviceError::Initialization
    pub fn download_bytes(&self, buffer: &t4a_cuda_runtime::Buffer) -> crate::Result<Vec<u8>> {
        let mut guard = self.submit();
        let mut pending = guard
            .download(buffer)
            .map_err(|error| crate::cuda::error::runtime_source("cuda download", error))?;
        pending
            .wait()
            .map_err(|error| crate::cuda::error::runtime_source("cuda download", error))
    }

    /// Admit one raw host-to-device upload and return its allocation.
    ///
    /// This is the seam's own upload path, used by callers that already hold bytes (the
    /// publication test queues work with it); a typed [`upload_tensor`] wraps it with
    /// the tensor and placement metadata.
    ///
    /// [`upload_tensor`]: super::upload_tensor
    ///
    /// # Errors
    ///
    /// [`CudaDeviceError::Initialization`] when the runtime cannot allocate or enqueue
    /// the copy.
    #[doc(hidden)]
    pub fn upload_bytes(&self, bytes: &[u8]) -> Result<t4a_cuda_runtime::Buffer, CudaDeviceError> {
        self.note_host_upload();
        let mut guard = self.submit();
        guard
            .upload(bytes)
            .map_err(|error| CudaDeviceError::Initialization {
                device: self.inner.device_id,
                operation: "t4a_cuda_runtime::Runtime::upload",
                source: Box::new(error),
            })
    }

    /// A zero-initialized 4-byte kernel status word, zeroed by a stream-ordered
    /// device memset instead of a host-to-device upload (#2701).
    pub(crate) fn zeroed_status_word(&self) -> Result<t4a_cuda_runtime::Buffer, CudaDeviceError> {
        let mut guard = self.submit();
        guard
            .alloc_zeroed(4, 4)
            .map_err(|error| CudaDeviceError::Initialization {
                device: self.inner.device_id,
                operation: "t4a_cuda_runtime::Runtime::alloc_zeroed",
                source: Box::new(error),
            })
    }

    /// Allocate a pinned host buffer owned by this runtime.
    ///
    /// # Errors
    ///
    /// [`CudaDeviceError::Initialization`] when the driver cannot allocate pinned
    /// memory.
    #[doc(hidden)]
    pub(crate) fn alloc_pinned(
        &self,
        bytes: usize,
    ) -> Result<t4a_cuda_runtime::PinnedHostBuffer, CudaDeviceError> {
        let mut guard = self.submit();
        guard
            .alloc_pinned(bytes)
            .map_err(|error| CudaDeviceError::Initialization {
                device: self.inner.device_id,
                operation: "t4a_cuda_runtime::Runtime::alloc_pinned",
                source: Box::new(error),
            })
    }

    /// Pinned staging allocations this runtime made, whoever asked.
    ///
    /// One for the first download and one per later growth of the staging buffer: a download that
    /// allocated per call would count every download instead.
    #[doc(hidden)]
    #[must_use]
    pub fn pinned_staging_allocations(&self) -> u64 {
        self.inner.pinned_staging_accounting.allocations()
    }

    /// What the download staging currently retains: bytes, pinned allocations, and the bound.
    ///
    /// Downloads reuse one page-locked host buffer, because pinning it costs about 1.9 ms beside a
    /// 19 us copy. The buffer is memory the OS cannot reclaim, so it is bounded (see
    /// [`CudaRuntime::set_pinned_staging_limit_bytes`]) and can be released early with
    /// [`CudaRuntime::clear_pinned_staging`].
    ///
    /// # Examples
    ///
    /// ```
    /// # fn main() -> Result<(), tenferro_gpu::cuda::CudaEngineError> {
    /// use tenferro_gpu::cuda::{gpu_available, CudaDeviceId, CudaRuntime};
    ///
    /// # if gpu_available() {
    /// let runtime = CudaRuntime::new(CudaDeviceId::from_ordinal(0))?;
    /// let stats = runtime.pinned_staging_stats();
    /// println!("{} bytes retained, {} allocations", stats.retained_bytes, stats.allocations);
    /// # }
    /// # Ok(())
    /// # }
    /// ```
    #[must_use]
    pub fn pinned_staging_stats(&self) -> PinnedStagingStats {
        let accounting = &self.inner.pinned_staging_accounting;
        PinnedStagingStats {
            retained_bytes: accounting.retained(),
            allocations: accounting.allocations(),
            limit_bytes: accounting.limit(),
        }
    }

    /// Bound the download staging, releasing a larger buffer at once.
    ///
    /// A download above this size still stages through host memory, but through a buffer released
    /// when that download returns, so nothing above the bound stays resident. Lowering the bound
    /// below what is retained releases the cached buffer; `usize::MAX` keeps every download.
    ///
    /// # Examples
    ///
    /// ```
    /// # fn main() -> Result<(), tenferro_gpu::cuda::CudaEngineError> {
    /// use tenferro_gpu::cuda::{gpu_available, CudaDeviceId, CudaRuntime};
    ///
    /// # if gpu_available() {
    /// let runtime = CudaRuntime::new(CudaDeviceId::from_ordinal(0))?;
    /// runtime.set_pinned_staging_limit_bytes(1024 * 1024);
    /// assert_eq!(runtime.pinned_staging_stats().limit_bytes, 1024 * 1024);
    /// # }
    /// # Ok(())
    /// # }
    /// ```
    pub fn set_pinned_staging_limit_bytes(&self, limit: usize) {
        self.inner.pinned_staging_accounting.set_limit(limit);
        self.release_staging_above(limit);
    }

    /// Release the retained download staging now.
    ///
    /// The next download pins a buffer again. Returns the bytes released, so a caller can tell the
    /// call apart from one that found nothing to release.
    ///
    /// # Examples
    ///
    /// ```
    /// # fn main() -> Result<(), tenferro_gpu::cuda::CudaEngineError> {
    /// use tenferro_gpu::cuda::{gpu_available, CudaDeviceId, CudaRuntime};
    ///
    /// # if gpu_available() {
    /// let runtime = CudaRuntime::new(CudaDeviceId::from_ordinal(0))?;
    /// let released = runtime.clear_pinned_staging();
    /// assert_eq!(runtime.pinned_staging_stats().retained_bytes, 0);
    /// # let _ = released;
    /// # }
    /// # Ok(())
    /// # }
    /// ```
    pub fn clear_pinned_staging(&self) -> usize {
        self.release_staging_above(0)
    }

    /// Drop the cached buffer when it exceeds `limit`, and report the bytes actually released.
    ///
    /// The free runs inside this runtime's raw scope, which makes the owning context current on
    /// this thread; without it `cuMemFreeHost` can fail with `CUDA_ERROR_INVALID_CONTEXT` on a
    /// thread that never activated the context. A failed free keeps the buffer and its accounting,
    /// because dropping the pointer would leak the allocation while reporting it released.
    fn release_staging_above(&self, limit: usize) -> usize {
        let Ok(mut slot) = self.inner.pinned_staging.lock() else {
            return 0;
        };
        let Some(entry) = slot.as_ref() else {
            return 0;
        };
        let released = entry.bytes();
        if released == 0 || released <= limit {
            return 0;
        }
        // No download is in flight: it would hold this lock, and it synchronizes before releasing
        // it, so nothing queued still reads this buffer.
        let pointer = entry.pointer();
        let freed = unsafe {
            self.with_raw_locked(Vec::new(), |_raw| {
                cudarc::driver::sys::cuMemFreeHost(pointer)
            })
        };
        match freed {
            Ok(cudarc::driver::sys::CUresult::CUDA_SUCCESS) => {
                *slot = None;
                self.inner.pinned_staging_accounting.record_retained(0);
                released
            }
            other => {
                // Keep the buffer: it is still allocated, so the accounting stays truthful and a
                // later clear can retry.
                drop(other);
                0
            }
        }
    }

    /// Wait for every queued operation and retire the detached handles it completes.
    ///
    /// # Errors
    ///
    /// [`CudaDeviceError::Initialization`] when the stream reports a failure.
    pub fn synchronize(&self) -> Result<(), CudaDeviceError> {
        self.inner
            .stream_waits
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        {
            // Hold the submission lock through the reclamation: a concurrent clone cannot
            // enqueue a transfer it then detaches in the gap between the stream wait and
            // the queue drain, which would free its pinned source while still queued.
            let mut guard = self.submit();
            guard
                .synchronize()
                .map_err(|error| CudaDeviceError::Initialization {
                    device: self.inner.device_id,
                    operation: "t4a_cuda_runtime::Runtime::synchronize",
                    source: Box::new(error),
                })?;
            self.retire_detached_with(&guard, true);
        }
        Ok(())
    }

    /// Completion checkpoints this runtime recorded on its stream.
    ///
    /// A scheduled run records one per node, unless it took the single-domain coalesced path,
    /// where submission order is the ordering and the run's retirement is the only barrier.
    /// Exposed so a regression test can pin that (#2396).
    #[doc(hidden)]
    pub fn completion_checkpoints(&self) -> u64 {
        self.inner
            .completion_checkpoints
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Record one completion checkpoint here, for callers that own the submission lock.
    pub(crate) fn note_completion_checkpoint(&self) {
        self.inner
            .completion_checkpoints
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    /// Stream barriers this runtime ran, including the ones a scheduled run's operations skip.
    ///
    /// Neither a prepared run's nodes nor a standalone operation's launch waits: a prepared run
    /// adds exactly the caller's own barrier and a standalone operation adds none (#2666).
    /// Exposed so the regression test can count real waits.
    #[doc(hidden)]
    pub fn stream_waits(&self) -> u64 {
        self.inner
            .stream_waits
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Host-to-device copies this runtime admitted, cumulative, by every upload path (a tensor
    /// upload, a raw byte upload, a pending upload from a pinned source, an extension scope's
    /// upload).
    ///
    /// Exposed so the regression tests can assert that a steady-state operation transfers nothing
    /// to the device: a pinned staging chunk is reused once idle, so the chunk counter alone can
    /// miss a copy (#2701).
    #[doc(hidden)]
    pub fn host_uploads(&self) -> u64 {
        self.inner
            .host_uploads
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Record one admitted host-to-device copy.
    pub(crate) fn note_host_upload(&self) {
        self.inner
            .host_uploads
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    /// Idle device memory the allocation pool keeps mapped before returning it to the driver.
    ///
    /// Reported next to [`Self::stats`] because under `CUmemoryPool` it is the bound the pool's
    /// retained bytes obey (`PERFORMANCE_TIPS.md`, Cache Ownership): raise it with
    /// `TENFERRO_CUDA_POOL_RELEASE_MIB` when a working set of live buffers exceeds it, which is
    /// what made every eager 3072^3 output allocation re-map its pages (#2381). Under `vmm`
    /// (`t4a_cuda_runtime::CachingAllocator`, whether selected by default or via explicit
    /// `TENFERRO_CUDA_ALLOCATOR=vmm`), no `CUmemoryPool` is created, so this value is stored and
    /// inert; [`Self::new`] warns once per process when `TENFERRO_CUDA_POOL_RELEASE_MIB` sets it.
    #[doc(hidden)]
    pub fn pool_release_threshold_bytes(&self) -> usize {
        self.inner.pool_release_threshold
    }

    /// Return idle device memory above `keep_bytes` to the driver now.
    ///
    /// Under the `vmm` caching allocator (`t4a_cuda_runtime::CachingAllocator`, whether selected by
    /// default or via explicit `TENFERRO_CUDA_ALLOCATOR=vmm`), `keep_bytes == 0` empties the
    /// caching allocator through `CachingAllocator::empty_cache`, and `keep_bytes > 0` returns
    /// [`CudaDeviceError::Initialization`] (wrapping `Unsupported`) because `CachingAllocator` has
    /// no partial-keep trim. Under `TENFERRO_CUDA_ALLOCATOR=pool` (or when a device without VMM
    /// support falls back to `CUmemoryPool`), the pool trims itself at the threshold recorded by
    /// [`Self::pool_release_threshold_bytes`] and this method trims idle memory down to
    /// `keep_bytes`, for example before handing the device to another library.
    ///
    /// # Errors
    ///
    /// [`CudaDeviceError::Initialization`] when `keep_bytes > 0` is requested under the `vmm`
    /// caching allocator (default or explicit `TENFERRO_CUDA_ALLOCATOR=vmm`; partial-keep trim is
    /// unsupported), or when the driver refuses the trim.
    #[doc(hidden)]
    pub fn trim_pool(&self, keep_bytes: usize) -> Result<(), CudaDeviceError> {
        let mut guard = self.submit();
        if let Some(allocator) = &self.inner.caching_allocator {
            if keep_bytes == 0 {
                return allocator
                    .empty_cache()
                    .map_err(|error| CudaDeviceError::Initialization {
                        device: self.inner.device_id,
                        operation: "t4a_cuda_runtime::CachingAllocator::empty_cache",
                        source: Box::new(error),
                    });
            }
            return Err(CudaDeviceError::Initialization {
                device: self.inner.device_id,
                operation: "t4a_cuda_runtime::CachingAllocator::empty_cache",
                source: Box::new(t4a_cuda_runtime::Error::Unsupported {
                    detail: format!(
                        "CachingAllocator supports only trim_pool(0) (empty_cache); \
                         non-zero keep_bytes ({keep_bytes}) is unsupported"
                    ),
                }),
            });
        }
        guard
            .trim_pool(keep_bytes)
            .map_err(|error| CudaDeviceError::Initialization {
                device: self.inner.device_id,
                operation: "t4a_cuda_runtime::Runtime::trim_pool",
                source: Box::new(error),
            })
    }

    /// Detached pending handles that have not been retired yet, the compatibility
    /// package's own count (upstream `pending_records` counts retirement epochs, a
    /// different quantity).
    #[doc(hidden)]
    pub fn pending_transfer_retirements(&self) -> u64 {
        self.inner
            .detached
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .len() as u64
    }

    /// Intentionally retain a dropped handle or failed post-enqueue package until its
    /// completion is observed.
    ///
    /// This queue is the owner of deliberate detachment: the handle `Drop` implementations
    /// move their package here with the transfer's completion, and a submission that
    /// fails after enqueueing moves its package here with `completion = None`. A package is
    /// never freed while the stream may still read or write it.
    pub(crate) fn detach(
        &self,
        keepalive: Box<dyn std::any::Any + Send>,
        completion: Option<t4a_cuda_runtime::Completion>,
    ) {
        self.inner
            .detached
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .push(Detached {
                keepalive,
                completion,
            });
    }

    /// Poll the detached packages without holding the queue lock across completion
    /// queries, which enter the provider's operation lock.
    ///
    /// Hold the submission lock across the snapshot and any reinsertion so a concurrent
    /// synchronisation cannot miss entries being polled. A stream-drain proof must come
    /// from the same lock acquisition.
    fn retire_detached_with(
        &self,
        _submission: &std::sync::MutexGuard<'_, t4a_cuda_runtime::Runtime>,
        stream_synchronized: bool,
    ) {
        let entries = {
            let mut detached = self
                .inner
                .detached
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            std::mem::take(&mut *detached)
        };
        let mut retained = Vec::with_capacity(entries.len());
        for mut entry in entries {
            if !entry.release_after(stream_synchronized) {
                retained.push(entry);
            }
        }
        if !retained.is_empty() {
            let mut detached = self
                .inner
                .detached
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            let mut concurrent = std::mem::take(&mut *detached);
            retained.append(&mut concurrent);
            *detached = retained;
        }
    }

    /// Release the detached packages whose completion is observed, keeping the rest.
    ///
    /// Reclamation is explicit: a package is only released once its own completion says
    /// the work is done (or a successful synchronisation proved the stream drained), so a
    /// queued transfer never loses its source or destination. A failed or missing
    /// completion is kept rather than dropped silently here.
    pub(crate) fn retire_detached(&self) {
        self.retire_detached_with(&self.submit(), false);
    }

    /// Synchronise and then reclaim what completed, for teardown paths that cannot
    /// report an error.
    pub(crate) fn synchronize_best_effort(&self) {
        let mut guard = self.submit();
        let proved = guard.synchronize().is_ok();
        self.retire_detached_with(&guard, proved);
    }

    /// Take the submission lock for one explicit transfer.
    pub(crate) fn submit(&self) -> std::sync::MutexGuard<'_, t4a_cuda_runtime::Runtime> {
        self.inner
            .runtime
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
    }
}

impl Drop for CudaRuntimeState {
    fn drop(&mut self) {
        // Last handle: drain the stream, then release the detached packages, foreign modules,
        // pinned staging, and runtime. A failure leaves completion unproved, so all of them —
        // including the runtime (and its `Arc<Domain>` / stream / `DeviceAllocator::close` hook)
        // and the caching allocator handle — are leaked instead of freeing memory or tearing down
        // the stream underneath unproven work.
        let proved = self
            .runtime
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .synchronize()
            .is_ok();
        // Snapshot the caching allocator summary at teardown, before `Domain::drop()` /
        // `DeviceAllocator::close()` runs (nothing reads the allocator counters afterwards).
        if let Some(allocator) = &self.caching_allocator {
            if super::pool_trace::enabled() {
                write_best_effort_warning(
                    &mut std::io::stderr(),
                    format_args!(
                        "tenferro-gpu: {} caching allocator at teardown (before close): {}",
                        super::pool_trace::TRACE_ENV,
                        super::vmm::format_stats(&allocator.stats()),
                    ),
                );
            }
        }
        if proved {
            let mut detached = self
                .detached
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            detached.clear();
            self.foreign_modules
                .lock()
                .unwrap_or_else(|poison| poison.into_inner())
                .clear_in_memory();
            // Drop pinned staging while the runtime still retains the CUDA context.
            drop(
                self.pinned_staging
                    .lock()
                    .unwrap_or_else(|poison| poison.into_inner())
                    .take(),
            );
            // SAFETY: `Drop::drop` runs once, no further code reads `self.runtime`, and
            // `synchronize()` above proved the stream drained. Dropping `runtime` here runs
            // `Domain::drop` (which invokes `DeviceAllocator::close` before destroying the stream)
            // before `self.caching_allocator` drops.
            unsafe {
                std::mem::ManuallyDrop::drop(&mut self.runtime);
            }
        } else {
            let leaked = std::mem::take(
                &mut *self
                    .detached
                    .lock()
                    .unwrap_or_else(|poison| poison.into_inner()),
            );
            std::mem::forget(leaked);
            self.foreign_modules
                .lock()
                .unwrap_or_else(|poison| poison.into_inner())
                .forget_in_memory();
            if let Some(staging) = self
                .pinned_staging
                .lock()
                .unwrap_or_else(|poison| poison.into_inner())
                .take()
            {
                std::mem::forget(staging);
            }
            if let Some(allocator) = self.caching_allocator.take() {
                std::mem::forget(allocator);
            }
            // `self.runtime` stays undropped (`ManuallyDrop`), leaking the runtime and its
            // `Arc<Domain>` so `Domain::drop` neither invokes `DeviceAllocator::close` nor
            // destroys the stream against unproven work.
        }
    }
}

impl std::fmt::Debug for CudaRuntime {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CudaRuntime")
            .field("device", &self.inner.device_id)
            .field("domain", &self.inner.allocation_domain)
            .finish()
    }
}

mod memory_info;
pub use memory_info::CudaMemoryInfo;

#[cfg(test)]
mod tests;
