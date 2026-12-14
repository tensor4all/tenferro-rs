//! cuFFT plan/workspace ownership and scoped session execution.
//!
//! Plan creation follows NVIDIA's documented manual-work-area sequence:
//! `cufftCreate`, `cufftSetAutoAllocation(plan, 0)`,
//! `cufftMakePlanMany64`, and a session-scoped workspace allocation combined
//! with `cufftSetWorkArea` inside the raw execution session. A plan with a
//! work-area limit asks `cufftGetSizeMany64` on the created handle first and
//! shrinks its batch until the answer fits, and is made again with a smaller
//! batch if the finished plan still exceeds the limit. The plan entry
//! retains only the required workspace byte size; each execution allocates a
//! fresh device workspace on the public raw session so no session-independent
//! device allocation must survive across `ExtensionCacheStore` lifetimes.
//! Every execution synchronizes the stream inside that raw session before the
//! work area is released, so a cached plan has no queued work that references
//! it. Plan retirement therefore never waits on the stream: `Drop` activates
//! the retained context and destroys the opaque cuFFT handle. A plan whose
//! execution barrier failed has unproven completion; it is leaked with its
//! library and runtime witnesses instead of being destroyed from `Drop`.

use std::collections::hash_map::DefaultHasher;
use std::ffi::c_void;
use std::hash::{Hash, Hasher};
use std::io::Write;
use std::mem::size_of;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use tenferro_gpu::cuda::raw::DeviceBytes;
use tenferro_gpu::cuda::{CudaEngine, CudaRuntime};
use tenferro_runtime::ExtensionCacheKey;
use tenferro_tensor::{Tensor, TensorScalar, TypedTensor};

use super::descriptor::{
    CufftDirection, CufftPlanDescriptor, CufftPlanKey, CufftPlanUse, CufftTransformKind,
};
use super::error::CudaFftError;
use super::ffi::{
    map_cufft_status, CufftApi, CufftHandle, CufftLibrary, CufftMakePlanMany64Fn, CufftStatus,
    CUFFT_C2C, CUFFT_C2R, CUFFT_D2Z, CUFFT_FORWARD, CUFFT_INVERSE, CUFFT_R2C, CUFFT_SUCCESS,
    CUFFT_Z2D, CUFFT_Z2Z,
};
use crate::FFT_EXTENSION_FAMILY_ID;

const OP: &str = "cuda_fft";

/// Cache namespace for operation-family-owned cuFFT plans.
pub(crate) const CUFFT_CACHE_NAMESPACE: &str = "cufft-plans";

/// A cleanup context used by the plan-construction and retirement guards.
///
/// Deliberately has no stream-wait step: retirement only destroys an opaque
/// handle whose executions already synchronized before releasing their work
/// area, so no cleanup path may block on the stream (#2206).
pub(crate) trait CufftCleanup {
    /// Run `f` with the retained runtime's context current; restoration of
    /// the caller's previous device/context on exit is best-effort (failures
    /// are logged to stderr, not returned).
    fn with_context<R2>(
        &self,
        op: &'static str,
        f: impl FnOnce() -> Result<R2, CudaFftError>,
    ) -> Result<R2, CudaFftError>;
}

impl CufftCleanup for CudaRuntime {
    fn with_context<R2>(
        &self,
        op: &'static str,
        f: impl FnOnce() -> Result<R2, CudaFftError>,
    ) -> Result<R2, CudaFftError> {
        self.with_current_context(op, f)
            .map_err(|source| CudaFftError::interop("cufft_plan_cleanup_context", source))?
    }
}

#[derive(Default)]
pub(crate) struct CleanupFailures {
    /// Failure to make the retained runtime's context current.
    pub(crate) context: Option<CudaFftError>,
    pub(crate) destroy: Option<CudaFftError>,
    /// True when vendor completion is unproven (a failed execution barrier, a
    /// context activation failure, or a failed destroy) and the complete
    /// plan/lifetime-witness bundle was intentionally leaked.
    pub(crate) resources_deferred: bool,
}

impl CleanupFailures {
    #[cfg(test)]
    pub(crate) fn is_empty(&self) -> bool {
        self.context.is_none() && self.destroy.is_none() && !self.resources_deferred
    }

    #[cfg(test)]
    pub(crate) fn is_deferred_only(&self) -> bool {
        self.context.is_none() && self.destroy.is_none() && self.resources_deferred
    }
}

/// Destroy one plan handle without panicking and without waiting on the stream.
///
/// The context-restoring guard runs `cufftDestroy`; restoration of the
/// caller's previous device/context on exit is best-effort (failures are
/// logged to stderr, not returned). Every cuFFT execution through this plan
/// synchronized its stream before releasing its work area, so no queued work
/// can still reference the handle. If the context cannot be made current or
/// the destroy call fails, the opaque plan, library witness and runtime
/// witness are intentionally leaked: destroying or dropping any of them could
/// race work whose completion was not proven.
pub(crate) fn destroy_handle<R>(
    runtime: &R,
    library: &Arc<CufftLibrary>,
    handle: &mut Option<CufftHandle>,
) -> CleanupFailures
where
    R: CufftCleanup + Clone,
{
    let mut failures = CleanupFailures::default();
    if handle.is_some() {
        let outcome = runtime.with_context("cufft_plan_cleanup", || {
            if let Some(plan) = *handle {
                // SAFETY: `plan` was returned by the same retained cuFFT
                // library's successful `cufftCreate` call, every execution
                // through it synchronized the stream, and it has not been
                // destroyed before this one-shot retirement path.
                let status = unsafe { (library.api.destroy)(plan) };
                map_cufft_status("cufftDestroy", status)?;
                handle.take();
            }
            Ok(())
        });
        if let Err(error) = outcome {
            // A typed destroy failure keeps its CufftStatus; any failure to
            // activate the retained context is reported separately.
            match error {
                CudaFftError::CufftStatus { .. } => failures.destroy = Some(error),
                _ => failures.context = Some(error),
            }
            failures.resources_deferred = true;
            defer_resources(runtime, library, handle);
            return failures;
        }
    }
    failures
}

/// Owns every witness needed to keep an unretired cuFFT operation valid.
///
/// This value is deliberately forgotten only when cleanup cannot prove that
/// vendor work has completed. There is no safe retry or process-global
/// quarantine for a plan whose context or destroy call failed.
struct DeferredCufftResources<R> {
    _handle: Option<CufftHandle>,
    _library: Arc<CufftLibrary>,
    _runtime: R,
}

fn defer_resources<R>(runtime: &R, library: &Arc<CufftLibrary>, handle: &mut Option<CufftHandle>)
where
    R: Clone,
{
    // The forgotten bundle retains the vendor plan, dynamic-library handle,
    // and CUDA context/runtime clone together until process exit. Dropping any
    // member independently could invalidate queued work after a failed cleanup
    // barrier.
    std::mem::forget(DeferredCufftResources {
        _handle: handle.take(),
        _library: Arc::clone(library),
        _runtime: runtime.clone(),
    });
}

/// Destroy one owned plan, as used by `CufftPlanEntry::Drop`.
pub(crate) fn destroy_entry_resources<R>(
    runtime: &R,
    library: &Arc<CufftLibrary>,
    plan: CufftHandle,
) -> CleanupFailures
where
    R: CufftCleanup + Clone,
{
    let mut handle = Some(plan);
    destroy_handle(runtime, library, &mut handle)
}

/// Leak one owned plan whose execution barrier failed, keeping every lifetime
/// witness alive. Used only from `CufftPlanEntry::Drop`.
pub(crate) fn defer_entry_resources<R>(
    runtime: &R,
    library: &Arc<CufftLibrary>,
    plan: CufftHandle,
) -> CleanupFailures
where
    R: Clone,
{
    let mut handle = Some(plan);
    defer_resources(runtime, library, &mut handle);
    CleanupFailures {
        resources_deferred: true,
        ..CleanupFailures::default()
    }
}

#[cold]
pub(crate) fn report_cleanup_failures(failures: CleanupFailures) {
    let mut stderr = std::io::stderr();
    let resources_deferred = failures.resources_deferred;
    if let Some(error) = failures.context {
        let _ = writeln!(
            stderr,
            "tenferro-fft: cuFFT cleanup could not activate the retained context: {error}"
        );
    }
    if let Some(error) = failures.destroy {
        let _ = writeln!(
            stderr,
            "tenferro-fft: cuFFT plan destroy failed during cleanup: {error}"
        );
    }
    if resources_deferred {
        let _ = writeln!(
            stderr,
            "tenferro-fft: cuFFT plan and lifetime witnesses were intentionally retained because completion could not be proven"
        );
    }
}

struct CufftConstructionGuard<R>
where
    R: CufftCleanup + Clone,
{
    library: Arc<CufftLibrary>,
    runtime: R,
    handle: Option<CufftHandle>,
}

impl<R> CufftConstructionGuard<R>
where
    R: CufftCleanup + Clone,
{
    fn new(library: Arc<CufftLibrary>, runtime: R) -> Self {
        Self {
            library,
            runtime,
            handle: None,
        }
    }

    fn disarm(mut self) -> Result<CufftHandle, CudaFftError> {
        self.handle
            .take()
            .ok_or_else(|| CudaFftError::internal("cuFFT construction completed without a handle"))
    }
}

impl<R> Drop for CufftConstructionGuard<R>
where
    R: CufftCleanup + Clone,
{
    fn drop(&mut self) {
        let failures = destroy_handle(&self.runtime, &self.library, &mut self.handle);
        report_cleanup_failures(failures);
    }
}

/// Build a plan with the manual create/auto-allocation/make-plan sequence and
/// rollback guard, leaving work-area binding to each raw execution session.
///
/// Returns the handle, its work-area bytes and the batch it covers, which is
/// below the descriptor's only when the descriptor carries a work-area limit.
/// A plan that turns out larger than the limit is destroyed and made again on
/// a new handle with fewer lines, until one line alone does not fit.
pub(crate) fn build_plan<R>(
    library: Arc<CufftLibrary>,
    runtime: R,
    mut descriptor: CufftPlanDescriptor,
) -> Result<(CufftHandle, usize, usize), CudaFftError>
where
    R: CufftCleanup + Clone,
{
    let limit = match descriptor.usage {
        CufftPlanUse::InPlace { work_area_limit } => work_area_limit,
        CufftPlanUse::OutOfPlace => None,
    };
    loop {
        let (guard, workspace_size) = make_plan(&library, &runtime, &mut descriptor, limit)?;
        // The query is exact in every size measured, but cuFFT documents it as
        // an estimate; the plan's own figure decides.
        if let Some(limit) = limit.filter(|&limit| workspace_size > limit) {
            // Two plans must not hold device memory at once.
            drop(guard);
            shrink_batch(&mut descriptor, workspace_size, limit)?;
            continue;
        }
        let batch = usize::try_from(descriptor.batch)
            .map_err(|_| CudaFftError::InvalidConfiguration { field: "batch" })?;
        return Ok((guard.disarm()?, workspace_size, batch));
    }
}

/// Create one handle and make its plan, after shrinking the batch to `limit`
/// by cuFFT's size query. Returns the guarded handle and its work-area bytes.
fn make_plan<R>(
    library: &Arc<CufftLibrary>,
    runtime: &R,
    descriptor: &mut CufftPlanDescriptor,
    limit: Option<usize>,
) -> Result<(CufftConstructionGuard<R>, usize), CudaFftError>
where
    R: CufftCleanup + Clone,
{
    let mut guard = CufftConstructionGuard::<R>::new(Arc::clone(library), runtime.clone());
    let mut handle = 0;
    // SAFETY: `handle` is a valid output slot and `library` retains the exact
    // cuFFT shared object from which this function pointer was loaded.
    let status = unsafe { (library.api.create)(&mut handle) };
    map_cufft_status("cufftCreate", status)?;
    guard.handle = Some(handle);

    // SAFETY: `handle` was returned by the preceding successful create call;
    // the auto-allocation flag is the documented integer C ABI parameter.
    let status = unsafe { (library.api.set_auto_allocation)(handle, 0) };
    map_cufft_status("cufftSetAutoAllocation", status)?;

    if let Some(limit) = limit {
        fit_batch_to_work_area(&library.api, handle, descriptor, limit)?;
    }
    // SAFETY: the descriptor owns rank-one arrays whose checked i64 values are
    // valid for `cufftMakePlanMany64`; the library handle remains alive.
    let workspace_size = unsafe { many_64(library.api.make_plan_many_64, handle, descriptor) }
        .map_err(|status| CudaFftError::CufftStatus {
            function: "cufftMakePlanMany64",
            status,
        })?;
    Ok((guard, workspace_size))
}

/// Shrink `descriptor.batch` until cuFFT reports a work area within `limit`.
///
/// `cufftGetSizeMany64` runs on the created, still unplanned handle and
/// allocates no device memory, so an oversized request is seen before a plan
/// exists. One line that is still too large is refused.
fn fit_batch_to_work_area(
    api: &CufftApi,
    handle: CufftHandle,
    descriptor: &mut CufftPlanDescriptor,
    limit: usize,
) -> Result<(), CudaFftError> {
    loop {
        // SAFETY: as for the `cufftMakePlanMany64` call in `build_plan`.
        let required =
            unsafe { many_64(api.get_size_many_64, handle, descriptor) }.map_err(|status| {
                CudaFftError::CufftStatus {
                    function: "cufftGetSizeMany64",
                    status,
                }
            })?;
        if required <= limit {
            return Ok(());
        }
        shrink_batch(descriptor, required, limit)?;
    }
}

/// Lower `descriptor.batch` in proportion after it needed `required` bytes,
/// which is more than `limit`. One line cannot be split, so it is refused.
///
/// The quotient is below the current batch, so repeated calls reach one line.
fn shrink_batch(
    descriptor: &mut CufftPlanDescriptor,
    required: usize,
    limit: usize,
) -> Result<(), CudaFftError> {
    if descriptor.batch == 1 {
        return Err(CudaFftError::WorkAreaLimit {
            n: descriptor.n[0],
            required,
            limit,
        });
    }
    let fitted = descriptor.batch as i128 * limit as i128 / required as i128;
    descriptor.batch = i64::try_from(fitted).unwrap_or(1).max(1);
    Ok(())
}

/// Call `cufftMakePlanMany64` or `cufftGetSizeMany64`, which share one
/// signature, and return the work-area bytes or the failing status.
///
/// # Safety
///
/// `handle` must be a live, unplanned handle of the library `call` came from.
unsafe fn many_64(
    call: CufftMakePlanMany64Fn,
    handle: CufftHandle,
    descriptor: &mut CufftPlanDescriptor,
) -> Result<usize, CufftStatus> {
    let mut work_size = 0usize;
    // SAFETY: the caller vouches for `handle`; every pointer names a live
    // rank-one array of the descriptor or the local output slot.
    let status = unsafe {
        call(
            handle,
            descriptor.rank,
            descriptor.n.as_mut_ptr(),
            descriptor.inembed.as_mut_ptr(),
            descriptor.istride,
            descriptor.idist,
            descriptor.onembed.as_mut_ptr(),
            descriptor.ostride,
            descriptor.odist,
            cufft_type(descriptor.kind),
            descriptor.batch,
            &mut work_size,
        )
    };
    if status == CUFFT_SUCCESS {
        Ok(work_size)
    } else {
        Err(status)
    }
}

fn cufft_type(kind: CufftTransformKind) -> i32 {
    match kind {
        CufftTransformKind::C2c32 => CUFFT_C2C,
        CufftTransformKind::C2c64 => CUFFT_Z2Z,
        CufftTransformKind::R2c32 => CUFFT_R2C,
        CufftTransformKind::R2c64 => CUFFT_D2Z,
        CufftTransformKind::C2r32 => CUFFT_C2R,
        CufftTransformKind::C2r64 => CUFFT_Z2D,
    }
}

pub(crate) fn direction(direction: CufftDirection) -> i32 {
    match direction {
        CufftDirection::Forward => CUFFT_FORWARD,
        CufftDirection::Inverse => CUFFT_INVERSE,
    }
}

/// Bind a plan to the session's current stream for the next vendor execution.
pub(crate) fn bind_plan_to_stream(
    library: &CufftLibrary,
    plan: CufftHandle,
    stream: u64,
) -> Result<(), CudaFftError> {
    let stream = usize::try_from(stream)
        .map_err(|_| CudaFftError::InvalidConfiguration { field: "stream" })?
        as *mut c_void;
    // SAFETY: `plan` belongs to `library`, and `stream` is borrowed from the
    // retained runtime for the duration of the raw session callback.
    let status = unsafe { (library.api.set_stream)(plan, stream) };
    map_cufft_status("cufftSetStream", status)
}

/// Bind a plan to a fresh session-scoped work area for the next execution.
pub(crate) fn bind_workspace_to_plan(
    library: &CufftLibrary,
    plan: CufftHandle,
    workspace: &DeviceBytes<'_>,
) -> Result<(), CudaFftError> {
    let mut work_area_result = Ok(());
    workspace.with_ptr(|ptr| {
        // SAFETY: the plan was created and the workspace pointer is scoped to
        // the session that remains alive through the subsequent synchronized
        // vendor execution.
        let status = unsafe { (library.api.set_work_area)(plan, ptr) };
        work_area_result = map_cufft_status("cufftSetWorkArea", status);
    });
    work_area_result
}

/// Combine a vendor-call error and a synchronization error captured inside a
/// raw execution session. Synchronization is always the suppressed error when
/// both are present, matching the retired lease-witness semantics.
pub(crate) fn merge_execution_errors(
    execution_error: Option<CudaFftError>,
    synchronization_error: Option<CudaFftError>,
) -> Result<(), CudaFftError> {
    match (execution_error, synchronization_error) {
        (Some(primary), Some(suppressed)) => {
            Err(CudaFftError::with_suppressed(primary, suppressed))
        }
        (Some(error), None) | (None, Some(error)) => Err(error),
        (None, None) => Ok(()),
    }
}

/// One cached cuFFT plan and its required work-area byte size.
///
/// Plans live only in the executing engine's own extension-cache store, which
/// the runtime lends to a run and the engine keeps between direct calls. The
/// store belongs to exactly one engine, and an engine owns exactly one logical
/// stream, so the store together with the runtime identity in
/// [`CufftPlanKey`] identifies both the engine and its stream.
///
// INVARIANT: stream identity is intentionally omitted from `CufftPlanKey`;
// mutable `CudaEngine` access serializes the runtime's one selectable
// current stream, and the entry is reachable only through the store of
// that one engine. A selectable multi-stream runtime must make stream identity
// part of this key before concurrent plan reuse is allowed.
//
// INVARIANT: the entry retains the plan handle and the required workspace byte
// size only. The device workspace allocation is session-scoped and is created
// fresh inside each raw execution session, so no session-independent device
// allocation outlives the plan handle in this cache.
pub(crate) struct CufftPlanEntry {
    pub(crate) library: Arc<CufftLibrary>,
    pub(crate) plan: CufftHandle,
    pub(crate) workspace_bytes: usize,
    /// The lines one execution covers: the key's batch, or fewer when an
    /// in-place plan was shrunk to its work-area limit.
    pub(crate) batch: usize,
    pub(crate) runtime: CudaRuntime,
    pub(crate) key: CufftPlanKey,
    retained_bytes: usize,
    /// Set when an execution's stream barrier failed. Completion of work that
    /// may still reference this plan is then unproven, so `Drop` leaks the
    /// handle and its witnesses instead of destroying them.
    pub(crate) retirement_unproven: AtomicBool,
}

// SAFETY: the library and runtime retain their executable/context witnesses;
// mutable execution and retirement are entered through one borrowed session
// and the cache's mutable typed-entry access.
unsafe impl Send for CufftPlanEntry {}
// SAFETY: every vendor call on the retained plan runs inside a raw scope opened
// through `&mut CudaEngine`, the one engine whose store holds the plan. The
// in-place path shares an entry through an `Arc`, under that same borrow.
unsafe impl Sync for CufftPlanEntry {}

/// Device memory one cuFFT plan keeps for a length that factors into 2, 3, 5
/// and 7, and the least any plan keeps.
const PLAN_TABLE_BYTES: usize = 2 << 20;

/// The logical bytes one cached plan is charged with.
///
/// Every entry owns host-side metadata: the library and runtime witnesses, the
/// plan handle, the workspace-size requirement, the covered batch, the key, and
/// the retirement witness. The work area is session-scoped and created fresh
/// inside each raw execution session, so it is not charged.
///
/// An in-place plan is also charged for the tables cuFFT keeps on the device.
/// cuFFT does not report them, so this is an estimate that errs high. Measured
/// on an A100 (cuFFT 11300, 234 C2C layouts), they depend on the length and not
/// on the batch: 2 MiB for every length made of the primes 2, 3, 5 and 7, up to
/// 2^27. Other lengths may use Bluestein's algorithm, whose tables have the
/// padded length that one line's work area has too; they stayed below 2 MiB
/// plus twice that work area, and reached 618 MiB for the prime 10000019.
pub(crate) fn retained_entry_bytes(
    usage: CufftPlanUse,
    n: usize,
    batch: usize,
    workspace_bytes: usize,
) -> usize {
    let metadata = size_of::<Arc<CufftLibrary>>()
        .saturating_add(size_of::<CudaRuntime>())
        .saturating_add(2 * size_of::<usize>())
        .saturating_add(size_of::<CufftPlanKey>())
        .saturating_add(size_of::<CufftHandle>())
        .saturating_add(size_of::<AtomicBool>());
    if usage == CufftPlanUse::OutOfPlace {
        return metadata;
    }
    let length_tables = if is_7_smooth(n) {
        0
    } else {
        workspace_bytes.div_ceil(batch.max(1)).saturating_mul(2)
    };
    metadata
        .saturating_add(PLAN_TABLE_BYTES)
        .saturating_add(length_tables)
}

/// True when `n` is a product of the primes 2, 3, 5 and 7.
fn is_7_smooth(mut n: usize) -> bool {
    if n == 0 {
        return false;
    }
    for prime in [2, 3, 5, 7] {
        while n.is_multiple_of(prime) {
            n /= prime;
        }
    }
    n == 1
}

/// Run cuFFT library loading and plan creation only for a non-empty batch.
///
/// The caller supplies the complete library/cache/plan closure so a zero-batch
/// execution can return without loading cuFFT or creating a plan.
pub(crate) fn with_cufft_plan_for_batch<T>(
    batch: usize,
    load_and_create: impl FnOnce() -> Result<T, CudaFftError>,
) -> Result<Option<T>, CudaFftError> {
    if batch == 0 {
        Ok(None)
    } else {
        load_and_create().map(Some)
    }
}

/// The typed input behind a CUDA FFT pair, or this module's dtype refusal.
fn fft_input<T: tenferro_tensor::TensorScalar>(
    input: &Tensor,
) -> Result<&TypedTensor<T>, CudaFftError> {
    input
        .as_typed::<T>()
        .ok_or(CudaFftError::InvalidConfiguration { field: "dtype" })
}

/// The typed output behind a CUDA FFT pair, or this module's dtype refusal.
fn fft_output<T: tenferro_tensor::TensorScalar>(
    output: &mut Tensor,
) -> Result<&mut TypedTensor<T>, CudaFftError> {
    output
        .as_typed_mut::<T>()
        .ok_or(CudaFftError::InvalidConfiguration { field: "dtype" })
}

impl CufftPlanEntry {
    /// Create a cached cuFFT plan entry on the exact retained runtime.
    pub(crate) fn create(
        session: &mut CudaEngine,
        key: CufftPlanKey,
        descriptor: CufftPlanDescriptor,
    ) -> Result<Self, CudaFftError> {
        let library = CufftLibrary::load()?;
        Self::create_with_library(session, library, key, descriptor)
    }

    fn create_with_library(
        session: &mut CudaEngine,
        library: Arc<CufftLibrary>,
        key: CufftPlanKey,
        descriptor: CufftPlanDescriptor,
    ) -> Result<Self, CudaFftError> {
        // Run the cuFFT create/make-plan sequence with the tenferro primary
        // context current; the caller's previous context is best-effort
        // restored afterwards (failures are logged, not returned).
        let runtime = session.runtime().clone();
        let runtime_for_cleanup = runtime.clone();
        let build_result = runtime
            .with_current_context(OP, || {
                build_plan(Arc::clone(&library), runtime_for_cleanup, descriptor)
            })
            .map_err(|source| CudaFftError::interop("cufft_plan_context", source))?;
        let (plan, workspace_size, batch) = build_result?;
        let workspace_bytes = workspace_size;
        let retained_bytes = retained_entry_bytes(key.usage, key.n, batch, workspace_bytes);
        Ok(Self {
            library,
            plan,
            workspace_bytes,
            batch,
            runtime,
            key,
            retained_bytes,
            retirement_unproven: AtomicBool::new(false),
        })
    }

    /// Execute this entry on the session's current stream. A synchronized raw
    /// session binds the plan stream and fresh work area, enqueues the cuFFT
    /// call, and blocks until completion; subsequent CUDA postprocessing may
    /// still remain queued on that stream.
    pub(crate) fn execute(
        &mut self,
        session: &mut CudaEngine,
        input: &Tensor,
        output: &mut Tensor,
    ) -> Result<(), CudaFftError> {
        match self.key.kind {
            CufftTransformKind::C2c32 => match (input.dtype(), output.dtype()) {
                (crate::DType::C32, crate::DType::C32) => self.execute_pair(
                    session,
                    fft_input::<num_complex::Complex32>(input)?,
                    fft_output::<num_complex::Complex32>(output)?,
                    |api, plan, input, output| {
                        // SAFETY: the raw-session tensor refs validate exact
                        // runtime residency and keep both buffers borrowed.
                        unsafe {
                            (api.exec_c2c)(plan, input, output, direction(self.key.direction))
                        }
                    },
                    "cufftExecC2C",
                ),
                _ => Err(CudaFftError::InvalidConfiguration { field: "dtype" }),
            },
            CufftTransformKind::C2c64 => match (input.dtype(), output.dtype()) {
                (crate::DType::C64, crate::DType::C64) => self.execute_pair(
                    session,
                    fft_input::<num_complex::Complex64>(input)?,
                    fft_output::<num_complex::Complex64>(output)?,
                    |api, plan, input, output| {
                        // SAFETY: the raw-session tensor refs validate exact
                        // runtime residency and keep both buffers borrowed.
                        unsafe {
                            (api.exec_z2z)(plan, input, output, direction(self.key.direction))
                        }
                    },
                    "cufftExecZ2Z",
                ),
                _ => Err(CudaFftError::InvalidConfiguration { field: "dtype" }),
            },
            CufftTransformKind::R2c32 => match (input.dtype(), output.dtype()) {
                (crate::DType::F32, crate::DType::C32) => self.execute_pair(
                    session,
                    fft_input::<f32>(input)?,
                    fft_output::<num_complex::Complex32>(output)?,
                    |api, plan, input, output| {
                        // SAFETY: the raw-session tensor refs validate exact
                        // runtime residency and keep both buffers borrowed.
                        unsafe { (api.exec_r2c)(plan, input, output) }
                    },
                    "cufftExecR2C",
                ),
                _ => Err(CudaFftError::InvalidConfiguration { field: "dtype" }),
            },
            CufftTransformKind::R2c64 => match (input.dtype(), output.dtype()) {
                (crate::DType::F64, crate::DType::C64) => self.execute_pair(
                    session,
                    fft_input::<f64>(input)?,
                    fft_output::<num_complex::Complex64>(output)?,
                    |api, plan, input, output| {
                        // SAFETY: the raw-session tensor refs validate exact
                        // runtime residency and keep both buffers borrowed.
                        unsafe { (api.exec_d2z)(plan, input, output) }
                    },
                    "cufftExecD2Z",
                ),
                _ => Err(CudaFftError::InvalidConfiguration { field: "dtype" }),
            },
            CufftTransformKind::C2r32 => match (input.dtype(), output.dtype()) {
                (crate::DType::C32, crate::DType::F32) => self.execute_pair(
                    session,
                    fft_input::<num_complex::Complex32>(input)?,
                    fft_output::<f32>(output)?,
                    |api, plan, input, output| {
                        // SAFETY: the raw-session tensor refs validate exact
                        // runtime residency and keep both buffers borrowed.
                        unsafe { (api.exec_c2r)(plan, input, output) }
                    },
                    "cufftExecC2R",
                ),
                _ => Err(CudaFftError::InvalidConfiguration { field: "dtype" }),
            },
            CufftTransformKind::C2r64 => match (input.dtype(), output.dtype()) {
                (crate::DType::C64, crate::DType::F64) => self.execute_pair(
                    session,
                    fft_input::<num_complex::Complex64>(input)?,
                    fft_output::<f64>(output)?,
                    |api, plan, input, output| {
                        // SAFETY: the raw-session tensor refs validate exact
                        // runtime residency and keep both buffers borrowed.
                        unsafe { (api.exec_z2d)(plan, input, output) }
                    },
                    "cufftExecZ2D",
                ),
                _ => Err(CudaFftError::InvalidConfiguration { field: "dtype" }),
            },
        }
    }

    fn execute_pair<T, U>(
        &self,
        session: &mut CudaEngine,
        input: &TypedTensor<T>,
        output: &mut TypedTensor<U>,
        mut call: impl FnMut(&CufftApi, CufftHandle, *mut c_void, *mut c_void) -> CufftStatus,
        function: &'static str,
    ) -> Result<(), CudaFftError>
    where
        T: TensorScalar + 'static,
        U: TensorScalar + 'static,
    {
        let mut execution_error = None;
        let mut synchronization_error = None;
        session
            .with_raw(OP, |raw| {
                // The stream handle is valid for this raw-session scope and is used immediately to
                // bind the cuFFT plan stream.
                let stream = raw.stream().raw_handle();
                if let Err(error) = bind_plan_to_stream(&self.library, self.plan, stream) {
                    execution_error = Some(error);
                    return Ok::<(), tenferro_tensor::Error>(());
                }
                let workspace = match raw.alloc_bytes(self.workspace_bytes, OP) {
                    Ok(workspace) => workspace,
                    Err(error) => {
                        execution_error =
                            Some(CudaFftError::interop("cufft_workspace_allocate", error));
                        return Ok::<(), tenferro_tensor::Error>(());
                    }
                };
                if let Err(error) = bind_workspace_to_plan(&self.library, self.plan, &workspace) {
                    execution_error = Some(error);
                    return Ok::<(), tenferro_tensor::Error>(());
                }
                // Retention guards hold reference-counted clones of the input
                // and output allocation handles. On a failed synchronization
                // barrier they are forgotten below so the allocations cannot be
                // reclaimed while the vendor may still be writing to them.
                let input_retained = match unsafe { raw.retain_tensor(input, OP) } {
                    Ok(guard) => guard,
                    Err(error) => {
                        execution_error =
                            Some(CudaFftError::interop("cufft_retain_input_handle", error));
                        return Ok::<(), tenferro_tensor::Error>(());
                    }
                };
                let output_retained = match unsafe { raw.retain_tensor(output, OP) } {
                    Ok(guard) => guard,
                    Err(error) => {
                        execution_error =
                            Some(CudaFftError::interop("cufft_retain_output_handle", error));
                        return Ok::<(), tenferro_tensor::Error>(());
                    }
                };
                let input_ref = match raw.tensor(input) {
                    Ok(reference) => reference,
                    Err(error) => {
                        execution_error =
                            Some(CudaFftError::interop("cufft_execute_input_pointer", error));
                        return Ok::<(), tenferro_tensor::Error>(());
                    }
                };
                let output_ref = match raw.tensor_mut(output) {
                    Ok(reference) => reference,
                    Err(error) => {
                        execution_error =
                            Some(CudaFftError::interop("cufft_execute_output_pointer", error));
                        return Ok::<(), tenferro_tensor::Error>(());
                    }
                };
                // Both refs are validated device spans of this runtime and the sizes were checked
                // against the plan descriptor.
                let status = call(
                    &self.library.api,
                    self.plan,
                    input_ref.raw_ptr(),
                    output_ref.raw_ptr(),
                );
                if let Err(error) = map_cufft_status(function, status) {
                    execution_error = Some(error);
                }
                if let Err(error) = raw.synchronize() {
                    synchronization_error =
                        Some(CudaFftError::interop("cufft_execute_synchronize", error));
                }
                // INVARIANT: failed synchronization cannot prove vendor completion, so the plan
                // handle's retirement is left unproven. The session's own allocations are not
                // leaked here: they are reclaimed in stream order, which is after any work the
                // stream still holds.
                if synchronization_error.is_some() {
                    let _ = (workspace, input_retained, output_retained);
                    // The plan handle itself cannot be proven idle either, so
                    // its retirement leaks the handle and its witnesses.
                    self.retirement_unproven.store(true, Ordering::Relaxed);
                }
                Ok::<(), tenferro_tensor::Error>(())
            })
            .map_err(|source| CudaFftError::interop("cufft_execute_session", source))?;

        merge_execution_errors(execution_error, synchronization_error)
    }

    pub(crate) fn retained_bytes(&self) -> usize {
        self.retained_bytes
    }

    pub(crate) fn matches_key(&self, key: &CufftPlanKey) -> bool {
        plan_key_discriminator_matches(&self.key, key)
    }
}

impl Drop for CufftPlanEntry {
    /// Retire the handle without waiting on the stream: every execution through
    /// this plan synchronized its stream before releasing its work area. A plan
    /// whose execution barrier failed has unproven completion and is leaked
    /// with its witnesses instead of being destroyed.
    fn drop(&mut self) {
        let failures = if self.retirement_unproven.load(Ordering::Relaxed) {
            defer_entry_resources(&self.runtime, &self.library, self.plan)
        } else {
            destroy_entry_resources(&self.runtime, &self.library, self.plan)
        };
        report_cleanup_failures(failures);
    }
}

/// Add the exact runtime witness to the cache discriminator while retaining
/// the full equality-bearing key in every entry. The identity component is
/// only a discriminator: collisions cannot cause unsafe reuse because
/// `CufftPlanEntry::matches_key` compares the retained runtime identity.
pub(crate) fn extension_plan_key_for_runtime(key: &CufftPlanKey) -> ExtensionCacheKey {
    let mut hasher = DefaultHasher::new();
    key.hash(&mut hasher);
    key.runtime_identity.hash(&mut hasher);
    ExtensionCacheKey::new(
        FFT_EXTENSION_FAMILY_ID,
        CUFFT_CACHE_NAMESPACE,
        hasher.finish(),
    )
}

pub(crate) fn plan_key_discriminator_matches<I: PartialEq>(
    stored: &CufftPlanKey<I>,
    requested: &CufftPlanKey<I>,
) -> bool {
    stored == requested
}
