//! The CUDA engine: one runtime, one submission owner, one module cache.

use std::marker::PhantomData;

use crate::cuda::{CudaDeviceError, CudaDeviceId};
use crate::gpu::GpuError;

use super::runtime::CudaRuntime;

/// A failure of the engine itself.
#[derive(Debug)]
#[non_exhaustive]
pub enum CudaEngineError {
    /// The runtime could not be opened.
    Open(CudaDeviceError),
    /// The engine was asked to plan or launch an operation it does not serve.
    Seam(GpuError),
}

impl std::fmt::Display for CudaEngineError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CudaEngineError::Open(error) => write!(f, "cannot open the CUDA engine: {error}"),
            CudaEngineError::Seam(error) => write!(f, "CUDA engine failure: {error}"),
        }
    }
}

impl std::error::Error for CudaEngineError {}

impl From<CudaDeviceError> for CudaEngineError {
    fn from(error: CudaDeviceError) -> Self {
        CudaEngineError::Open(error)
    }
}

impl From<GpuError> for CudaEngineError {
    fn from(error: GpuError) -> Self {
        CudaEngineError::Seam(error)
    }
}

/// How many prepared-program runs the engine retires lazily before draining the oldest.
const MAX_PENDING_RUNS: usize = 16;

/// The runtime engine id this backend registers under.
pub(crate) const DEFAULT_RUNTIME_ENGINE_ID: &str = "tenferro.cuda.default.v1";

/// The built-in CUDA engine id, which is a valid identifier by construction.
pub(crate) fn default_runtime_engine_id() -> tenferro_runtime::EngineId {
    match tenferro_runtime::EngineId::new(DEFAULT_RUNTIME_ENGINE_ID) {
        Ok(id) => id,
        Err(_) => unreachable!("the built-in CUDA engine id is a valid identifier"),
    }
}

/// A CUDA engine: one runtime, one numerical submission path, one module cache.
///
/// `Send`, not `Sync`: submission borrows the runtime mutably on the calling thread.
/// A downstream crate that hands an engine to one worker at a time is unaffected;
/// two threads submitting concurrently must serialise outside the engine. Explicit
/// host transfers go through [`CudaRuntime`](super::CudaRuntime), which serialises on
/// the same runtime's submission lock.
pub struct CudaEngine {
    runtime: CudaRuntime,
    /// The cuTENSOR handle, created on the first contraction: a plan cache lives beside
    /// it, so a contraction reuses its plan instead of planning on every call.
    cutensor: Option<super::Cutensor>,
    /// The cuBLAS handle, created on the first BLAS-1 vendor call.
    cublas: Option<super::Cublas>,
    /// The runtime engine id this engine runs prepared programs as.
    runtime_engine_id: tenferro_runtime::EngineId,
    /// Extension caches the runtime lends to extension executors during a run.
    ///
    /// The run takes this store out of the engine and puts it back afterwards, so anything an
    /// operation stores here is dropped at the end of the run it was created in.
    ///
    /// `None` only while the store is lent out, so a take moves it instead of building a
    /// placeholder store (#2587).
    pub(crate) extension_caches: std::cell::RefCell<Option<tenferro_runtime::ExtensionCacheStore>>,
    /// Active limits recorded while the extension store is lent out.
    lent_extension_cache_limits: Option<tenferro_runtime::ExtensionCacheLimits>,
    /// Limits set while the extension store is lent out, applied on restore.
    pending_extension_cache_limits: Option<tenferro_runtime::ExtensionCacheLimits>,
    /// Resources a vendor call creates once per engine and reuses in every later session: a
    /// cuSOLVER handle, a cuBLAS handle, their stream bindings.
    ///
    /// Deliberately not the store above. A run lends `extension_caches` away for its duration, so a
    /// handle created during a run would be dropped with it and rebuilt on the next call — on the
    /// A100 host that was 17 `cudaMalloc` + 3 stream creations per linalg AD call, ~1.2 ms of the
    /// per-call time (#2382).
    pub(crate) vendor_resources: std::cell::RefCell<tenferro_runtime::ExtensionCacheStore>,
    /// Resources created in `vendor_resources` instead of reused. A handle that outlives its run
    /// keeps this flat across runs; a handle rebuilt per run raises it once per run.
    pub(crate) vendor_resource_inits: std::cell::Cell<u64>,
    /// Dispatchers whose translation units are already prepared. Preparing one is a runtime
    /// round trip, so an operation reuses the set its predecessors built.
    pub(crate) prepared: std::cell::RefCell<super::dispatch::PreparedDispatchers>,
    /// Fused activation regions already compiled and bound for this engine (#2530); see
    /// `FusedActivationKernels` for the ownership and capacity contract.
    pub(crate) fused_activations:
        std::cell::RefCell<super::structural::activation::FusedActivationKernels>,
    /// Fused elementwise regions already compiled and bound for this engine (#2972); see
    /// `FusedRegionKernels` for the ownership and capacity contract.
    pub(crate) fused_regions:
        std::cell::RefCell<super::structural::elementwise_region::FusedRegionKernels>,
    /// Specialized single-axis `index_select` (#3109) and by-value `axpby` (#3108) kernels
    /// compiled once per engine; see `FastKernels` for the ownership and fixed-capacity contract.
    pub(crate) fast_kernels: std::cell::RefCell<super::structural::fast_kernels::FastKernels>,
    /// Host scalars uploaded once and kept for the scalar-operand hooks (#2701); see
    /// `DeviceScalars` for the ownership and capacity contract.
    pub(crate) device_scalars: super::structural::device_scalars::DeviceScalars,
    /// Prepared-program runs whose device work may still be in flight; they are retired at the
    /// next synchronise, when the queue grows past [`MAX_PENDING_RUNS`], or at drop.
    pending_runs: Vec<Box<dyn tenferro_runtime::EventDomainRun>>,
    /// Set when the runtime reported an unrecoverable failure.
    broken: bool,
    /// How many borrowed views this engine materialized into a compact operand copy.
    ///
    /// A native read entry consumes an operand's own layout, so this stays put; it moves only
    /// where an operation still has to stage a view (a rank the by-value layout cannot carry,
    /// or an entry that has no stride-consuming kernel yet). Measurement for the read-entry
    /// tests, not a public surface: [`CudaEngine::staged_reads`] is crate-private.
    staged_reads: std::cell::Cell<u64>,
    /// How many materializations this engine took through the catalogue's tiled transpose.
    ///
    /// The tiled entry serves a subset of the geometries the generic strided materialization
    /// does, so which one ran is the selection rule's only observable form. Measurement for the
    /// transpose tests, not a public surface: [`CudaEngine::tiled_transposes`] is crate-private.
    tiled_transposes: std::cell::Cell<u64>,
    /// How many permutations this engine took through cuTENSOR.
    ///
    /// Same role as `tiled_transposes`: the vendor serves the layouts the catalogue's by-value
    /// entries cannot, and which provider ran is the routing rule's observable form.
    vendor_permutations: std::cell::Cell<u64>,
    /// How many of those the vendor could not serve, so the catalogue's entry did.
    ///
    /// A routed view falls back only when the library or its plan is unavailable, and both
    /// providers write the whole destination; the counter keeps that visible instead of silent.
    vendor_permutation_fallbacks: std::cell::Cell<u64>,
    /// How many single-axis gathers ran through the specialized `index_select` fast path (#3109).
    fast_index_selects: std::cell::Cell<u64>,
    /// How many contiguous `axpby_read_into_accum` calls ran through the flat by-value kernel (#3108).
    fast_axpby_flat: std::cell::Cell<u64>,
    /// How many strided `axpby_read_into_accum` calls ran through the strided by-value kernel (#3108).
    fast_axpby_strided: std::cell::Cell<u64>,
    // `!Sync` explicitly rather than by inheritance from the runtime's auto traits.
    _not_sync: PhantomData<std::cell::Cell<()>>,
}

// The engine moves between threads with its runtime and is deliberately not shared:
// `_not_sync` above makes `CudaEngine: !Sync`. `Send` is asserted here.
const _: fn() = || {
    fn assert_send<T: Send>() {}
    assert_send::<CudaEngine>();
};

impl CudaEngine {
    /// Open the CUDA engine on `device_id`.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// # fn main() {
    /// use tenferro_gpu::cuda::{CudaDeviceId, CudaEngine};
    ///
    /// # #[cfg(feature = "cuda")]
    /// let engine = CudaEngine::open(CudaDeviceId::from_ordinal(0));
    /// # let _ = engine;
    /// # }
    /// ```
    ///
    /// # Errors
    ///
    /// [`CudaEngineError::Open`] when the device is unknown or the driver cannot open
    /// it.
    pub fn open(device_id: CudaDeviceId) -> Result<CudaEngine, CudaEngineError> {
        Ok(CudaEngine {
            runtime: CudaRuntime::new(device_id)?,
            cutensor: None,
            cublas: None,
            runtime_engine_id: default_runtime_engine_id(),
            extension_caches: std::cell::RefCell::new(Some(
                tenferro_runtime::ExtensionCacheStore::default(),
            )),
            lent_extension_cache_limits: None,
            pending_extension_cache_limits: None,
            vendor_resources: std::cell::RefCell::new(
                tenferro_runtime::ExtensionCacheStore::default(),
            ),
            vendor_resource_inits: std::cell::Cell::new(0),
            prepared: std::cell::RefCell::new(super::dispatch::PreparedDispatchers::default()),
            fused_activations: std::cell::RefCell::default(),
            fused_regions: std::cell::RefCell::default(),
            fast_kernels: std::cell::RefCell::default(),
            device_scalars: Default::default(),
            pending_runs: Vec::new(),
            broken: false,
            staged_reads: std::cell::Cell::new(0),
            tiled_transposes: std::cell::Cell::new(0),
            vendor_permutations: std::cell::Cell::new(0),
            vendor_permutation_fallbacks: std::cell::Cell::new(0),
            fast_index_selects: std::cell::Cell::new(0),
            fast_axpby_flat: std::cell::Cell::new(0),
            fast_axpby_strided: std::cell::Cell::new(0),
            _not_sync: PhantomData,
        })
    }

    /// Retention limits of this engine's extension cache store.
    ///
    /// The default is [`tenferro_runtime::ExtensionCacheLimits::default()`]:
    /// 256 entries and `DEFAULT_EXTENSION_CACHE_RETAINED_BYTES` (64 MiB) of
    /// logical retained bytes. The byte bound counts the logical bytes entries
    /// report, not allocator overhead or RSS; an entry may include an explicit
    /// estimate for a device-resident vendor table it keeps (for example
    /// in-place cuFFT plans).
    ///
    /// Set the limit with [`CudaEngine::set_extension_cache_limits`]; taking the
    /// store with `take_extension_caches`, calling `set_limits`, and restoring
    /// it is no longer needed to change the limit.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::num::NonZeroUsize;
    /// use tenferro_gpu::cuda::{gpu_available, CudaDeviceId, CudaEngine};
    /// use tenferro_runtime::ExtensionCacheLimits;
    ///
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// if gpu_available() {
    ///     let mut engine = CudaEngine::open(CudaDeviceId::from_ordinal(0))?;
    ///     let limits = ExtensionCacheLimits::default()
    ///         .with_max_retained_bytes(NonZeroUsize::new(1 << 20).unwrap());
    ///     engine.set_extension_cache_limits(limits);
    ///     assert_eq!(engine.extension_cache_limits(), limits);
    /// }
    /// # Ok(())
    /// # }
    /// ```
    pub fn extension_cache_limits(&self) -> tenferro_runtime::ExtensionCacheLimits {
        match self.extension_caches.borrow().as_ref() {
            Some(store) => store.limits(),
            None => self
                .pending_extension_cache_limits
                .or(self.lent_extension_cache_limits)
                .unwrap_or_default(),
        }
    }

    /// Set the entry-count and retained-byte limits of this engine's extension
    /// cache store.
    ///
    /// Shrinking either limit evicts least-recently-used entries immediately.
    /// If the store is currently lent out, the limit is recorded and applied
    /// when it is restored. An entry inserted later that alone exceeds the byte
    /// limit is dropped at
    /// insertion and reported by the store's `put` return value and
    /// `over_limit_insertions` counter. The byte bound counts logical bytes
    /// reported by entries, not allocator overhead or RSS; an entry may include
    /// an explicit estimate for a device-resident vendor table it keeps. The
    /// default is [`CudaEngine::extension_cache_limits`]'s default (256 entries
    /// and 64 MiB); raise the byte bound when retained extension state above
    /// 64 MiB is reused across calls.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::num::NonZeroUsize;
    /// use tenferro_gpu::cuda::{gpu_available, CudaDeviceId, CudaEngine};
    /// use tenferro_runtime::ExtensionCacheLimits;
    ///
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// if gpu_available() {
    ///     let mut engine = CudaEngine::open(CudaDeviceId::from_ordinal(0))?;
    ///     let limits = ExtensionCacheLimits::default()
    ///         .with_max_retained_bytes(NonZeroUsize::new(256 << 20).unwrap());
    ///     engine.set_extension_cache_limits(limits);
    ///     assert_eq!(engine.extension_cache_limits(), limits);
    /// }
    /// # Ok(())
    /// # }
    /// ```
    pub fn set_extension_cache_limits(&mut self, limits: tenferro_runtime::ExtensionCacheLimits) {
        if let Some(store) = self.extension_caches.get_mut().as_mut() {
            store.set_limits(limits);
        } else {
            self.pending_extension_cache_limits = Some(limits);
        }
    }

    /// Retained entries and logical bytes of the vendor resources this engine holds.
    ///
    /// Reported like every other engine cache (`PERFORMANCE_TIPS.md`, Cache Ownership): a vendor
    /// handle charges no logical payload, so the entry count is what a caller watches.
    #[doc(hidden)]
    pub fn vendor_resource_stats(&self) -> tenferro_runtime::CacheStats {
        let store = self.vendor_resources.borrow();
        store.stats(tenferro_runtime::ExtensionCacheSelector::All)
    }

    /// Drop the vendor handles this engine retains; the next call rebuilds them.
    #[doc(hidden)]
    pub fn clear_vendor_resources(&mut self) {
        self.vendor_resources.borrow_mut().clear();
    }

    /// Vendor resources this engine created rather than reused.
    ///
    /// A resource outlives the run that created it, so a second identical run does not raise
    /// this. Exposed so the regression test can pin that lifetime (#2382).
    #[doc(hidden)]
    pub fn vendor_resource_inits(&self) -> u64 {
        self.vendor_resource_inits.get()
    }

    /// Publish a produced value with a frontier a reader can wait on.
    ///
    /// The frontier is one completion checkpoint recorded on this engine's stream, so
    /// admission never synchronises; a reader polls
    /// [`SourcePublication::frontier_ready`](super::publication::SourcePublication::frontier_ready)
    /// or waits for it.
    ///
    /// # Errors
    ///
    /// [`PublicationAdmissionError::Rejected`] when the value is not a CUDA allocation
    /// of this engine, and [`PublicationAdmissionError::Runtime`] when the checkpoint
    /// cannot be recorded.
    #[doc(hidden)]
    pub fn publish(
        &mut self,
        value: tenferro_tensor::Tensor,
    ) -> Result<super::publication::SourcePublication, super::publication::PublicationAdmissionError>
    {
        use super::publication::{
            PublicationAdmissionError, RejectedPublication, SourcePublication,
        };

        let Some(storage) = super::pending::cuda_storage(&value) else {
            return Err(PublicationAdmissionError::Rejected(Box::new(
                RejectedPublication {
                    value,
                    reason: "the value is not a CUDA allocation",
                },
            )));
        };
        // A reader waits on *this* engine's stream frontier, so a value from another
        // allocation domain (a second engine on the same ordinal included) is not ordered by it.
        if storage.device_ordinal() != self.runtime.device_ordinal()
            || storage.domain() != self.runtime().allocation_domain_id()
        {
            return Err(PublicationAdmissionError::Rejected(Box::new(
                RejectedPublication {
                    value,
                    reason: "the value belongs to another engine",
                },
            )));
        }
        let frontier = {
            let mut guard = self.runtime.submit();
            guard
                .checkpoint()
                .map_err(|error| PublicationAdmissionError::Runtime(Box::new(error)))?
        };
        Ok(SourcePublication::new(
            value,
            frontier,
            std::sync::Arc::clone(&self.runtime.inner),
        ))
    }

    /// The runtime engine id this engine registers under.
    #[doc(hidden)]
    pub fn runtime_engine_id(&self) -> &tenferro_runtime::EngineId {
        &self.runtime_engine_id
    }

    /// Identity of the runtime this engine owns.
    pub fn runtime_identity(&self) -> super::runtime::CudaRuntimeIdentity {
        self.runtime.identity().clone()
    }

    /// The device this engine opened.
    pub(crate) fn device_id(&self) -> super::CudaDeviceId {
        self.runtime.device_id()
    }

    /// How many operand reads this engine materialized instead of reading in place.
    ///
    /// The counter measures one thing: a borrowed view resolved into a compact device copy so a
    /// kernel that cannot address the view's layout can run. An operation's required output
    /// allocation and its output writes are not counted.
    #[cfg(test)]
    pub(crate) fn staged_reads(&self) -> u64 {
        self.staged_reads.get()
    }

    /// Record one operand materialization for [`CudaEngine::staged_reads`].
    pub(crate) fn note_staged_read(&self) {
        self.staged_reads.set(self.staged_reads.get() + 1);
    }

    /// How many materializations this engine took through the catalogue's tiled transpose.
    #[cfg(test)]
    pub(crate) fn tiled_transposes(&self) -> u64 {
        self.tiled_transposes.get()
    }

    /// Record one tiled transpose for [`CudaEngine::tiled_transposes`].
    pub(crate) fn note_tiled_transpose(&self) {
        self.tiled_transposes.set(self.tiled_transposes.get() + 1);
    }

    /// How many permutations this engine took through cuTENSOR.
    #[cfg(test)]
    pub(crate) fn vendor_permutations(&self) -> u64 {
        self.vendor_permutations.get()
    }

    /// Record one vendor permutation for [`CudaEngine::vendor_permutations`].
    pub(crate) fn note_vendor_permutation(&self) {
        self.vendor_permutations
            .set(self.vendor_permutations.get() + 1);
    }

    /// How many routed permutations the vendor could not serve.
    #[cfg(test)]
    pub(crate) fn vendor_permutation_fallbacks(&self) -> u64 {
        self.vendor_permutation_fallbacks.get()
    }

    /// Record one routed permutation the catalogue had to serve instead.
    pub(crate) fn note_vendor_permutation_fallback(&self) {
        self.vendor_permutation_fallbacks
            .set(self.vendor_permutation_fallbacks.get() + 1);
    }

    /// How many gathers ran through the specialized `index_select` fast path (#3109).
    #[cfg(test)]
    pub(crate) fn fast_index_selects(&self) -> u64 {
        self.fast_index_selects.get()
    }

    /// Record one specialized `index_select` launch.
    pub(crate) fn note_fast_index_select(&self) {
        self.fast_index_selects
            .set(self.fast_index_selects.get() + 1);
    }

    /// How many `axpby_read_into_accum` calls ran through the flat by-value kernel (#3108).
    #[cfg(test)]
    pub(crate) fn fast_axpby_flat(&self) -> u64 {
        self.fast_axpby_flat.get()
    }

    /// Record one flat by-value `axpby` launch.
    pub(crate) fn note_fast_axpby_flat(&self) {
        self.fast_axpby_flat.set(self.fast_axpby_flat.get() + 1);
    }

    /// How many `axpby_read_into_accum` calls ran through the strided by-value kernel (#3108).
    #[cfg(test)]
    pub(crate) fn fast_axpby_strided(&self) -> u64 {
        self.fast_axpby_strided.get()
    }

    /// Record one strided by-value `axpby` launch.
    pub(crate) fn note_fast_axpby_strided(&self) {
        self.fast_axpby_strided
            .set(self.fast_axpby_strided.get() + 1);
    }

    /// Refuse numerical submission on an engine the runtime marked broken.
    ///
    /// # Errors
    ///
    /// [`CudaEngineError::Seam`] with the seam's `Broken` cause after an unrecoverable failure; the
    /// engine can still synchronise and retire, which is what teardown needs.
    pub(crate) fn ensure_healthy(&self) -> Result<(), CudaEngineError> {
        if self.broken {
            return Err(CudaEngineError::Seam(crate::gpu::GpuError::Broken {
                detail: "the runtime marked this engine broken".to_string(),
            }));
        }
        Ok(())
    }

    /// The engine's cuTENSOR handle, created on first use.
    ///
    /// # Errors
    ///
    /// [`CudaEngineError::Seam`] when the library cannot be loaded or the handle cannot
    /// be created on this runtime's context.
    pub(crate) fn cutensor(&mut self) -> Result<&mut super::Cutensor, CudaEngineError> {
        if self.cutensor.is_none() {
            self.cutensor =
                Some(super::Cutensor::new(&self.runtime).map_err(CudaEngineError::from)?);
        }
        Ok(self.cutensor.as_mut().expect("set above"))
    }

    /// The engine's cuBLAS handle, created on first use.
    ///
    /// # Errors
    ///
    /// [`CudaEngineError::Seam`] when the library cannot be loaded or the handle cannot
    /// be created on this runtime's context.
    pub(crate) fn cublas(&mut self) -> Result<&mut super::Cublas, CudaEngineError> {
        if self
            .cublas
            .as_ref()
            .is_some_and(|handle| handle.mode_unproven())
        {
            // A handle whose pointer mode could not be re-established is not reused: every entry
            // reads its coefficients in the mode it sets, so an unproven mode would turn a host
            // coefficient into a device address.
            self.cublas = None;
        }
        if self.cublas.is_none() {
            self.cublas = Some(super::Cublas::new(&self.runtime).map_err(CudaEngineError::from)?);
        }
        Ok(self.cublas.as_mut().expect("set above"))
    }

    /// Fold one conjugate dot of two compact spans into `result`.
    ///
    /// The vendor state stays here: the engine owns the handle, its lifetime and the pointer
    /// mode every entry of it shares.
    ///
    /// # Errors
    ///
    /// [`CudaEngineError::Seam`] when the library cannot be loaded, its handle cannot be created
    /// on this runtime's context, or the vendor call rejects the shape it was given.
    pub(crate) fn vendor_dot(
        &mut self,
        dtype: t4a_cuda_kernels::DType,
        len: i64,
        x: &t4a_cuda_runtime::Buffer,
        y: &t4a_cuda_runtime::Buffer,
        result: &t4a_cuda_runtime::Buffer,
    ) -> Result<(), CudaEngineError> {
        self.cublas()?
            .dot(dtype, len, x, y, result)
            .map_err(CudaEngineError::Seam)
    }

    /// The runtime this engine owns.
    pub fn runtime(&self) -> &CudaRuntime {
        &self.runtime
    }
}

impl std::fmt::Debug for CudaEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CudaEngine")
            .field("device", &self.runtime.device_id())
            .finish()
    }
}

impl Drop for CudaEngine {
    fn drop(&mut self) {
        // Best effort: drain the stream so a publication's frontier is complete when
        // the engine goes away. A buffer keeps the allocation domain alive; this
        // never closes a runtime that another handle still uses.
        self.runtime.synchronize_best_effort();
    }
}

impl tenferro_runtime::ExecutionEngine for CudaEngine {
    fn target(&self) -> tenferro_runtime::EngineTarget {
        tenferro_runtime::EngineTarget::new(
            self.runtime_engine_id.clone(),
            tenferro_runtime::ExecutionContextIdentity::of::<CudaEngine>(),
            Some(self.runtime.allocation_domain_id()),
        )
    }

    fn take_extension_caches(&mut self) -> tenferro_runtime::ExtensionCacheStore {
        let store = self.extension_caches.get_mut().take();
        debug_assert!(
            store.is_some(),
            "extension caches taken twice without a restore"
        );
        // A second take is a caller logic error; release builds hand out an
        // empty store so the engine stays usable.
        match store {
            Some(store) => {
                self.lent_extension_cache_limits = Some(store.limits());
                self.pending_extension_cache_limits = None;
                store
            }
            None => tenferro_runtime::ExtensionCacheStore::default(),
        }
    }

    fn restore_extension_caches(&mut self, mut caches: tenferro_runtime::ExtensionCacheStore) {
        let slot = self.extension_caches.get_mut();
        debug_assert!(slot.is_none(), "extension caches restored without a take");
        if let Some(limits) = self.pending_extension_cache_limits.take() {
            caches.set_limits(limits);
        }
        self.lent_extension_cache_limits = None;
        *slot = Some(caches);
    }

    fn mark_broken(&mut self) {
        self.broken = true;
    }

    fn is_broken(&self) -> bool {
        self.broken
    }

    fn event_domain_driver(&self) -> std::sync::Arc<dyn tenferro_runtime::EventDomainDriver> {
        std::sync::Arc::new(super::event_domain::StreamEventDomainDriver::new(
            self.runtime.clone(),
        ))
    }

    fn retire_run(
        &mut self,
        run: Box<dyn tenferro_runtime::EventDomainRun>,
    ) -> tenferro_runtime::Result<()> {
        // The run's device work stays ordered on this engine's stream, so its outputs are usable
        // by later operations right away; it is retired at the next synchronise, at drop, or when
        // too many accumulate.
        self.pending_runs.push(run);
        if self.pending_runs.len() > MAX_PENDING_RUNS {
            let mut oldest = self.pending_runs.remove(0);
            oldest.drain()?;
        }
        Ok(())
    }

    fn synchronize(&mut self) -> tenferro_runtime::Result<()> {
        let synchronized = self
            .runtime
            .synchronize()
            .map_err(super::event_domain::event_domain_error);
        // Every queued run is retired even when the runtime itself failed: otherwise a broken
        // runtime would keep its runs queued forever.
        let mut first_error = None;
        for mut run in self.pending_runs.drain(..) {
            if let Err(error) = run.drain() {
                first_error.get_or_insert(error);
            }
        }
        match (synchronized, first_error) {
            (Ok(()), None) => Ok(()),
            (Err(error), _) | (_, Some(error)) => Err(error),
        }
    }

    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}
