//! cuTENSOR contraction on the runtime's own stream, with shape-keyed plans.
//!
//! The handle is created once per runtime. A contraction's plan and its workspace limit depend
//! only on its descriptor signature — dtype, modes, extents and strides — so the plan is cached
//! by exactly that signature: the first call with a signature pays descriptor creation, the
//! workspace estimate and the plan build (a *cold* plan), and every later call with the
//! same signature reuses it (a *warm* hit). A warm plan runs no cuTENSOR planning work at
//! all, which is what U3's "zero compile, zero planning on the warm path" invariant needs
//! from the vendor side. The workspace buffer itself is not cached: each call borrows one
//! from the runtime's pool and releases it in stream order (`workspace`).
//!
//! Executes inside the runtime's raw scope on the runtime's stream, so the four operands
//! and the workspace are registered in that scope and the library call is ordered with the
//! kernels that produced or will consume them.

use std::collections::HashMap;
use std::ffi::c_void;

use cudarc::cutensor::sys as ct;
use t4a_cuda_kernels::DType;
use t4a_cuda_runtime::{Buffer as DeviceBuffer, RawResource};

use crate::gpu::GpuError;

use super::runtime::CudaRuntime;

/// The cuTENSOR entry points this adapter calls.
///
/// Loaded from the library file [`load_library`] found, which keeps the search order under
/// this crate's control (`TENFERRO_CUTENSOR_PATH`, then the distribution's subdirectory)
/// instead of a fixed list of sonames.
#[derive(Clone, Copy)]
struct Vtable {
    create: unsafe extern "C" fn(*mut ct::cutensorHandle_t) -> ct::cutensorStatus_t,
    destroy: unsafe extern "C" fn(ct::cutensorHandle_t) -> ct::cutensorStatus_t,
    create_tensor_descriptor: unsafe extern "C" fn(
        ct::cutensorHandle_t,
        *mut ct::cutensorTensorDescriptor_t,
        u32,
        *const i64,
        *const i64,
        ct::cudaDataType_t,
        u32,
    ) -> ct::cutensorStatus_t,
    destroy_tensor_descriptor:
        unsafe extern "C" fn(ct::cutensorTensorDescriptor_t) -> ct::cutensorStatus_t,
    create_contraction: unsafe extern "C" fn(
        ct::cutensorHandle_t,
        *mut ct::cutensorOperationDescriptor_t,
        ct::cutensorTensorDescriptor_t,
        *const i32,
        ct::cutensorOperator_t,
        ct::cutensorTensorDescriptor_t,
        *const i32,
        ct::cutensorOperator_t,
        ct::cutensorTensorDescriptor_t,
        *const i32,
        ct::cutensorOperator_t,
        ct::cutensorTensorDescriptor_t,
        *const i32,
        ct::cutensorComputeDescriptor_t,
    ) -> ct::cutensorStatus_t,
    destroy_operation_descriptor:
        unsafe extern "C" fn(ct::cutensorOperationDescriptor_t) -> ct::cutensorStatus_t,
    create_plan_preference: unsafe extern "C" fn(
        ct::cutensorHandle_t,
        *mut ct::cutensorPlanPreference_t,
        ct::cutensorAlgo_t,
        ct::cutensorJitMode_t,
    ) -> ct::cutensorStatus_t,
    destroy_plan_preference:
        unsafe extern "C" fn(ct::cutensorPlanPreference_t) -> ct::cutensorStatus_t,
    estimate_workspace_size: unsafe extern "C" fn(
        ct::cutensorHandle_t,
        ct::cutensorOperationDescriptor_t,
        ct::cutensorPlanPreference_t,
        ct::cutensorWorksizePreference_t,
        *mut u64,
    ) -> ct::cutensorStatus_t,
    create_plan: unsafe extern "C" fn(
        ct::cutensorHandle_t,
        *mut ct::cutensorPlan_t,
        ct::cutensorOperationDescriptor_t,
        ct::cutensorPlanPreference_t,
        u64,
    ) -> ct::cutensorStatus_t,
    destroy_plan: unsafe extern "C" fn(ct::cutensorPlan_t) -> ct::cutensorStatus_t,
    plan_get_attribute: unsafe extern "C" fn(
        ct::cutensorHandle_t,
        ct::cutensorPlan_t,
        ct::cutensorPlanAttribute_t,
        *mut c_void,
        usize,
    ) -> ct::cutensorStatus_t,
    contract: unsafe extern "C" fn(
        ct::cutensorHandle_t,
        ct::cutensorPlan_t,
        *const c_void,
        *const c_void,
        *const c_void,
        *const c_void,
        *const c_void,
        *mut c_void,
        *mut c_void,
        u64,
        ct::cudaStream_t,
    ) -> ct::cutensorStatus_t,
    create_permutation: unsafe extern "C" fn(
        ct::cutensorHandle_t,
        *mut ct::cutensorOperationDescriptor_t,
        ct::cutensorTensorDescriptor_t,
        *const i32,
        ct::cutensorOperator_t,
        ct::cutensorTensorDescriptor_t,
        *const i32,
        ct::cutensorComputeDescriptor_t,
    ) -> ct::cutensorStatus_t,
    permute: unsafe extern "C" fn(
        ct::cutensorHandle_t,
        ct::cutensorPlan_t,
        *const c_void,
        *const c_void,
        *mut c_void,
        ct::cudaStream_t,
    ) -> ct::cutensorStatus_t,
}

impl Vtable {
    fn load(library: &libloading::Library) -> Result<Vtable, GpuError> {
        // SAFETY: each symbol is bound with its declared cuTENSOR signature and stays
        // valid for as long as the library does (which is process-lifetime here).
        unsafe {
            let symbol = |name: &[u8]| -> Result<*mut c_void, GpuError> {
                library
                    .get::<*mut c_void>(name)
                    .map(|value| *value)
                    .map_err(|error| GpuError::Unavailable {
                        detail: format!("{}: {error}", String::from_utf8_lossy(name)),
                    })
            };
            macro_rules! bind {
                ($name:literal, $ty:ty) => {{
                    let raw = symbol(concat!($name, "\0").as_bytes())?;
                    std::mem::transmute::<*mut c_void, $ty>(raw)
                }};
            }
            Ok(Vtable {
                create: bind!(
                    "cutensorCreate",
                    unsafe extern "C" fn(*mut ct::cutensorHandle_t) -> ct::cutensorStatus_t
                ),
                destroy: bind!(
                    "cutensorDestroy",
                    unsafe extern "C" fn(ct::cutensorHandle_t) -> ct::cutensorStatus_t
                ),
                create_tensor_descriptor: bind!(
                    "cutensorCreateTensorDescriptor",
                    unsafe extern "C" fn(
                        ct::cutensorHandle_t,
                        *mut ct::cutensorTensorDescriptor_t,
                        u32,
                        *const i64,
                        *const i64,
                        ct::cudaDataType_t,
                        u32,
                    ) -> ct::cutensorStatus_t
                ),
                destroy_tensor_descriptor: bind!(
                    "cutensorDestroyTensorDescriptor",
                    unsafe extern "C" fn(ct::cutensorTensorDescriptor_t) -> ct::cutensorStatus_t
                ),
                create_contraction: bind!(
                    "cutensorCreateContraction",
                    unsafe extern "C" fn(
                        ct::cutensorHandle_t,
                        *mut ct::cutensorOperationDescriptor_t,
                        ct::cutensorTensorDescriptor_t,
                        *const i32,
                        ct::cutensorOperator_t,
                        ct::cutensorTensorDescriptor_t,
                        *const i32,
                        ct::cutensorOperator_t,
                        ct::cutensorTensorDescriptor_t,
                        *const i32,
                        ct::cutensorOperator_t,
                        ct::cutensorTensorDescriptor_t,
                        *const i32,
                        ct::cutensorComputeDescriptor_t,
                    ) -> ct::cutensorStatus_t
                ),
                destroy_operation_descriptor: bind!(
                    "cutensorDestroyOperationDescriptor",
                    unsafe extern "C" fn(ct::cutensorOperationDescriptor_t) -> ct::cutensorStatus_t
                ),
                create_plan_preference: bind!(
                    "cutensorCreatePlanPreference",
                    unsafe extern "C" fn(
                        ct::cutensorHandle_t,
                        *mut ct::cutensorPlanPreference_t,
                        ct::cutensorAlgo_t,
                        ct::cutensorJitMode_t,
                    ) -> ct::cutensorStatus_t
                ),
                destroy_plan_preference: bind!(
                    "cutensorDestroyPlanPreference",
                    unsafe extern "C" fn(ct::cutensorPlanPreference_t) -> ct::cutensorStatus_t
                ),
                estimate_workspace_size: bind!(
                    "cutensorEstimateWorkspaceSize",
                    unsafe extern "C" fn(
                        ct::cutensorHandle_t,
                        ct::cutensorOperationDescriptor_t,
                        ct::cutensorPlanPreference_t,
                        ct::cutensorWorksizePreference_t,
                        *mut u64,
                    ) -> ct::cutensorStatus_t
                ),
                create_plan: bind!(
                    "cutensorCreatePlan",
                    unsafe extern "C" fn(
                        ct::cutensorHandle_t,
                        *mut ct::cutensorPlan_t,
                        ct::cutensorOperationDescriptor_t,
                        ct::cutensorPlanPreference_t,
                        u64,
                    ) -> ct::cutensorStatus_t
                ),
                destroy_plan: bind!(
                    "cutensorDestroyPlan",
                    unsafe extern "C" fn(ct::cutensorPlan_t) -> ct::cutensorStatus_t
                ),
                plan_get_attribute: bind!(
                    "cutensorPlanGetAttribute",
                    unsafe extern "C" fn(
                        ct::cutensorHandle_t,
                        ct::cutensorPlan_t,
                        ct::cutensorPlanAttribute_t,
                        *mut c_void,
                        usize,
                    ) -> ct::cutensorStatus_t
                ),
                contract: bind!(
                    "cutensorContract",
                    unsafe extern "C" fn(
                        ct::cutensorHandle_t,
                        ct::cutensorPlan_t,
                        *const c_void,
                        *const c_void,
                        *const c_void,
                        *const c_void,
                        *const c_void,
                        *mut c_void,
                        *mut c_void,
                        u64,
                        ct::cudaStream_t,
                    ) -> ct::cutensorStatus_t
                ),
                create_permutation: bind!(
                    "cutensorCreatePermutation",
                    unsafe extern "C" fn(
                        ct::cutensorHandle_t,
                        *mut ct::cutensorOperationDescriptor_t,
                        ct::cutensorTensorDescriptor_t,
                        *const i32,
                        ct::cutensorOperator_t,
                        ct::cutensorTensorDescriptor_t,
                        *const i32,
                        ct::cutensorComputeDescriptor_t,
                    ) -> ct::cutensorStatus_t
                ),
                permute: bind!(
                    "cutensorPermute",
                    unsafe extern "C" fn(
                        ct::cutensorHandle_t,
                        ct::cutensorPlan_t,
                        *const c_void,
                        *const c_void,
                        *mut c_void,
                        ct::cudaStream_t,
                    ) -> ct::cutensorStatus_t
                ),
            })
        }
    }
}

/// A one-line adapter so a vendor call site reads `(call)(..).pipe(check_vendor(name))`.
trait Pipe: Sized {
    fn pipe<R>(self, then: impl FnOnce(Self) -> R) -> R {
        then(self)
    }
}
impl<T> Pipe for T {}

fn check_vendor(
    op: &'static str,
    call: &'static str,
) -> impl FnOnce(ct::cutensorStatus_t) -> Result<(), GpuError> {
    move |status| check(status, op, call)
}

/// Refuse a non-success cuTENSOR status with the call that produced it.
fn check(
    status: ct::cutensorStatus_t,
    op: &'static str,
    call: &'static str,
) -> Result<(), GpuError> {
    if status == ct::cutensorStatus_t::CUTENSOR_STATUS_SUCCESS {
        Ok(())
    } else {
        Err(GpuError::Unsupported {
            op,
            detail: format!("{call} returned {status:?}"),
        })
    }
}

/// Library file names tried in order; `TENFERRO_CUTENSOR_PATH` (`:` separated) overrides.
const DEFAULT_PATHS: &[&str] = &[
    "/usr/lib/x86_64-linux-gnu/libcutensor/12/libcutensor.so.2",
    "libcutensor.so.2",
    "libcutensor.so",
];

/// One contraction operand: its modes, extents and element strides.
#[derive(Debug, Clone, Copy)]
#[doc(hidden)]
pub struct Operand<'a> {
    /// The device allocation.
    pub buffer: &'a DeviceBuffer,
    /// Mode label per dimension, as cuTENSOR indexes them.
    pub modes: &'a [i32],
    /// Extent per dimension.
    pub extents: &'a [i64],
    /// Element stride per dimension.
    pub strides: &'a [i64],
}

/// A contraction `d = alpha * a * b + beta * c` in the caller's modes.
#[derive(Debug, Clone, Copy)]
#[doc(hidden)]
pub struct Contraction<'a> {
    /// Dtype of all four operands.
    pub dtype: DType,
    /// Left operand.
    pub a: Operand<'a>,
    /// Right operand.
    pub b: Operand<'a>,
    /// Addend operand; `None` means `beta` is ignored and `d` is overwritten.
    pub c: Option<Operand<'a>>,
    /// Destination.
    pub d: Operand<'a>,
    /// Scale of the product, as `(re, im)`; the library reads it at the compute type's width.
    pub alpha: (f64, f64),
    /// Scale of the addend, as `(re, im)`; non-zero requires `c`.
    pub beta: (f64, f64),
    /// Whether the left operand is conjugated.
    pub conj_a: bool,
    /// Whether the right operand is conjugated.
    pub conj_b: bool,
}

impl Contraction<'_> {
    /// The coefficient pair the library reads, at the width the compute type expects.
    ///
    /// For a complex dtype the library wants a two-field complex scalar, and for a real one
    /// a single scalar of that width — passing a wider value makes it read the wrong bytes.
    fn coefficient(dtype: DType, value: (f64, f64)) -> Result<Coefficient, GpuError> {
        let (re, im) = value;
        Ok(match dtype {
            DType::F32 => Coefficient::F32([re as f32]),
            DType::F64 => Coefficient::F64([re]),
            DType::C32 => Coefficient::C32([re as f32, im as f32]),
            DType::C64 => Coefficient::C64([re, im]),
            other => {
                return Err(GpuError::unsupported(
                    "contract",
                    format!("cuTENSOR serves F32, F64, C32 and C64 here, not {other:?}"),
                ))
            }
        })
    }
}

/// A permutation `out[modes_b] = in[modes_a]`: `cutensorPermute` over two descriptors.
///
/// The library owns the layouts the catalogue's by-value entries cannot address — a rank above
/// their limit after axis merging — and, as with a contraction, only the dtypes a compute
/// descriptor serves.
#[derive(Debug, Clone, Copy)]
#[doc(hidden)]
pub struct Permutation<'a> {
    /// Dtype of both operands.
    pub dtype: DType,
    /// The operand that is read.
    pub input: Operand<'a>,
    /// The operand that is written.
    pub output: Operand<'a>,
    /// Byte offset of the input's first element inside its buffer: a descriptor carries extents
    /// and strides but no offset, so a strided view's base moves the pointer instead.
    pub input_offset_bytes: u64,
}

/// A cuTENSOR scalar operand, laid out as the compute type expects.
#[derive(Clone, Copy)]
enum Coefficient {
    /// One `float`.
    F32([f32; 1]),
    /// One `double`.
    F64([f64; 1]),
    /// `cuFloatComplex`.
    C32([f32; 2]),
    /// `cuDoubleComplex`.
    C64([f64; 2]),
}

impl Coefficient {
    fn as_ptr(&self) -> *const std::ffi::c_void {
        match self {
            Coefficient::F32(value) => value.as_ptr().cast(),
            Coefficient::F64(value) => value.as_ptr().cast(),
            Coefficient::C32(value) => value.as_ptr().cast(),
            Coefficient::C64(value) => value.as_ptr().cast(),
        }
    }
}

/// How many plans (host-side handles and each plan's workspace limit) one handle retains
/// on a device of at least [`LARGE_DEVICE_BYTES`]. Measured on a 107-plan workload: 123 / 109 / 0 /
/// 0 evictions at bounds 32 / 64 / 128 / 256, so 128 removes them (#2706, #2777).
const MAX_CACHED_PLANS: usize = 128;
/// The bound on a device smaller than [`LARGE_DEVICE_BYTES`]: what a card that cannot hold the
/// working set of a large workload keeps (the bound before #2777).
const SMALL_DEVICE_CACHED_PLANS: usize = 32;
/// The device memory from which [`MAX_CACHED_PLANS`] applies: 64 GiB or more, the 80 GiB class.
/// The allocation pool's 90 % default budget lets such a workload keep 51-65 GiB resident between
/// runs (#2706); that is the pool's idle retention, not plan memory. A plan adds only host
/// handles (a call borrows its workspace from the pool), so the plan bound costs no device memory
/// of its own.
/// Smaller cards, the 48 GiB A6000/A40/L40S tier included, keep the small bound.
const LARGE_DEVICE_BYTES: u64 = 64 << 30;

/// The plan-cache bound for a device of `total_memory_bytes` (0 when unknown, which takes the
/// small bound).
fn plan_cache_bound(total_memory_bytes: u64) -> usize {
    if total_memory_bytes >= LARGE_DEVICE_BYTES {
        MAX_CACHED_PLANS
    } else {
        SMALL_DEVICE_CACHED_PLANS
    }
}
/// How many evicted plans may wait at once for the stream to pass their last use.
///
/// An evicted plan holds only host-side cuTENSOR handles (each call borrows its own workspace),
/// so this bounds host memory, not device memory. It is reached only when the host runs this many
/// evictions ahead of the device; the oldest is then waited for on its own event, which leaves
/// the work queued after it running (tenferro-rs #2706).
const MAX_RETIRING_PLANS: usize = SMALL_DEVICE_CACHED_PLANS;
/// Largest descriptor rank a contraction operand may have. cuTENSOR takes the rank as a
/// `u32` and the mode labels as `i32`, so `i32::MAX` is the tighter of the two; the bound
/// also keeps the `i32` label counter in `dot_modes` from overflowing.
pub(crate) const MAX_TENSOR_MODES: usize = i32::MAX as usize;

/// A cached plan and the workspace it was planned with.
struct CachedPlan {
    descriptors: [ct::cutensorTensorDescriptor_t; 4],
    plan: ct::cutensorPlan_t,
    preference: ct::cutensorPlanPreference_t,
    operation: ct::cutensorOperationDescriptor_t,
    /// The bytes each call borrows ([`workspace::run_with_workspace`]) and passes to the library
    /// as its workspace size: the plan's `CUTENSOR_PLAN_REQUIRED_WORKSPACE` for a contraction
    /// whose library reported it, otherwise the limit the plan was created with
    /// ([`workspace::call_bytes`]).
    workspace_bytes: u64,
}

/// An evicted plan kept until the stream has passed every launch that could use it.
///
/// Every launch of a plan goes on the runtime's one stream, and a plan is only launched while it
/// is cached, so an event recorded on that stream when the plan is evicted completes after its
/// last use. That event is the completion proof; a stream drain proves the same thing, but stalls
/// the host until all later work too has finished and lets the allocation pool trim (#2706).
struct RetiringPlan {
    plan: CachedPlan,
    event: cudarc::driver::sys::CUevent,
}
/// Why a permutation request did not run.
#[doc(hidden)]
#[derive(Debug)]
pub enum PermuteFailure {
    /// Nothing was submitted: the request cannot be planned, or the plan cache cannot retire an
    /// entry. The destination is untouched, so the catalogue's own entry can still produce it.
    Unusable(GpuError),
    /// The planned call failed. The destination may be partly written, so this is an error.
    Submitted(GpuError),
}

impl PermuteFailure {
    /// The underlying failure.
    pub fn into_error(self) -> GpuError {
        match self {
            PermuteFailure::Unusable(error) | PermuteFailure::Submitted(error) => error,
        }
    }
}

/// Native handles that a plan under construction owns, and that leak if the build stops.
///
/// Every handle is recorded as soon as the library returned it, so a refusal at any later
/// stage — the next descriptor, the operation, the preference, the workspace estimate, the plan
/// itself, or a plan cache that cannot evict — destroys exactly the handles that already
/// exist. An armed guard hands them to the plan cache instead.
struct PlanBuild {
    runtime: CudaRuntime,
    vtable: Vtable,
    descriptors: [ct::cutensorTensorDescriptor_t; 4],
    operation: ct::cutensorOperationDescriptor_t,
    preference: ct::cutensorPlanPreference_t,
    plan: ct::cutensorPlan_t,
    armed: bool,
}

impl PlanBuild {
    fn new(runtime: &CudaRuntime, vtable: &Vtable) -> PlanBuild {
        PlanBuild {
            runtime: runtime.clone(),
            vtable: *vtable,
            descriptors: [std::ptr::null_mut(); 4],
            operation: std::ptr::null_mut(),
            preference: std::ptr::null_mut(),
            plan: std::ptr::null_mut(),
            armed: false,
        }
    }

    /// Record a descriptor the library just created.
    fn set_descriptor(&mut self, index: usize, handle: ct::cutensorTensorDescriptor_t) {
        self.descriptors[index] = handle;
        live::record();
    }

    /// Record the operation descriptor the library just created.
    fn set_operation(&mut self, handle: ct::cutensorOperationDescriptor_t) {
        self.operation = handle;
        live::record();
    }

    /// Record the plan preference the library just created.
    fn set_preference(&mut self, handle: ct::cutensorPlanPreference_t) {
        self.preference = handle;
        live::record();
    }

    /// Record the plan the library just created.
    fn set_plan(&mut self, handle: ct::cutensorPlan_t) {
        self.plan = handle;
        live::record();
    }

    /// Hand the handles to the plan cache, so dropping the guard does not destroy them.
    fn into_cached(mut self, workspace_bytes: u64) -> CachedPlan {
        self.armed = true;
        CachedPlan {
            descriptors: self.descriptors,
            plan: self.plan,
            preference: self.preference,
            operation: self.operation,
            workspace_bytes,
        }
    }
}

impl Drop for PlanBuild {
    fn drop(&mut self) {
        if self.armed {
            return;
        }
        let descriptors = self.descriptors;
        let (plan, preference, operation) = (self.plan, self.preference, self.operation);
        let vtable = self.vtable;
        // SAFETY: the raw scope activates the context these handles belong to, and a handle is
        // only ever recorded after the library returned it; nothing has run against this plan,
        // so destroying it without draining the stream is the order a refused build leaves.
        unsafe {
            let _ = self.runtime.with_raw_locked(Vec::new(), |_raw| {
                if !plan.is_null() {
                    let _ = (vtable.destroy_plan)(plan);
                    live::retire();
                }
                if !preference.is_null() {
                    let _ = (vtable.destroy_plan_preference)(preference);
                    live::retire();
                }
                if !operation.is_null() {
                    let _ = (vtable.destroy_operation_descriptor)(operation);
                    live::retire();
                }
                for descriptor in descriptors {
                    if !descriptor.is_null() {
                        let _ = (vtable.destroy_tensor_descriptor)(descriptor);
                        live::retire();
                    }
                }
            });
        }
    }
}

/// Counters that make a leaked plan handle visible to a test.
///
/// A plan builds once per shape, so two relaxed atomic adds per handle cost nothing measurable
/// and are the only way a test can tell "the failure path destroyed its handles" from "the
/// failure path left them behind" — the driver cannot report a leaked descriptor.
mod live {
    use std::sync::atomic::{AtomicU64, Ordering};

    static CREATED: AtomicU64 = AtomicU64::new(0);
    static RETIRED: AtomicU64 = AtomicU64::new(0);

    /// One handle the library created.
    pub(super) fn record() {
        CREATED.fetch_add(1, Ordering::Relaxed);
    }

    /// One handle that was destroyed.
    pub(super) fn retire() {
        RETIRED.fetch_add(1, Ordering::Relaxed);
    }

    /// Handles created so far in this process.
    #[cfg(test)]
    pub(super) fn created() -> u64 {
        CREATED.load(Ordering::Relaxed)
    }

    /// Handles destroyed so far in this process.
    #[cfg(test)]
    pub(super) fn retired() -> u64 {
        RETIRED.load(Ordering::Relaxed)
    }
}

/// Handles created and destroyed so far, for the leak test.
#[cfg(test)]
pub(crate) fn plan_handles() -> (u64, u64) {
    (live::created(), live::retired())
}

/// Make the next plan build of `op` fail right after `stage` handles exist (**crate-private**).
///
/// The only reachable failure mode a test can arrange without a broken driver is a refused
/// ``cutensorCreateTensorDescriptor``; every later stage needs the vendor to refuse a request it
/// accepts, so it is injected here instead. The arm disarms itself once used.
#[cfg(test)]
pub(crate) fn arm_plan_build_failure(stage: u64) {
    FAIL_AT.store(stage, std::sync::atomic::Ordering::Relaxed);
}

#[cfg(test)]
static FAIL_AT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Make the next contraction plan build treat its `CUTENSOR_WORKSPACE_DEFAULT` estimate as
/// refused (**crate-private**), so the no-recommendation fallback can be exercised on a device
/// whose library always answers. The arm disarms itself once used.
#[cfg(test)]
pub(crate) fn arm_no_recommendation() {
    NO_RECOMMENDATION.store(true, std::sync::atomic::Ordering::Relaxed);
}

#[cfg(test)]
static NO_RECOMMENDATION: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether a test armed [`arm_no_recommendation`]; always `false` outside tests.
fn take_no_recommendation() -> bool {
    #[cfg(test)]
    return NO_RECOMMENDATION.swap(false, std::sync::atomic::Ordering::Relaxed);
    #[cfg(not(test))]
    false
}

/// A contraction's per-call workspace: from the old pool, or from the device allocator when the
/// runtime opened with `TENFERRO_CUDA_ALLOCATOR=vmm` (#3030). There is no workspace cache of its
/// own in either case.
enum Workspace {
    /// A pool buffer, registered in the raw scope of the call.
    Pool(DeviceBuffer),
    /// A device-allocator block. It is not a runtime buffer, so it is not registered; it stays
    /// valid until it is dropped after the call was enqueued, and the allocator hands its bytes
    /// only to later work on the same stream.
    Device(super::vmm::DeviceAllocation),
}

/// The runtime as the source of a contraction's per-call workspace.
struct RuntimePool<'a>(&'a CudaRuntime);

impl workspace::WorkspacePool for RuntimePool<'_> {
    type Buffer = Workspace;
    type Error = GpuError;

    fn take(&mut self, bytes: u64) -> Result<Workspace, GpuError> {
        if self.0.device_alloc_enabled() {
            // Scratch needs no zero fill: nothing reads it before the library writes it.
            return self.0.device_allocate(bytes).map(Workspace::Device);
        }
        let bytes = usize::try_from(bytes).map_err(|_| GpuError::Unavailable {
            detail: format!("a {bytes}-byte cuTENSOR workspace does not fit the address space"),
        })?;
        // Zeroed, not uninitialised: the raw scope registers only initialised buffers, and
        // `assume_init` would claim every byte written, which a library's scratch never is.
        let mut guard = self.0.submit();
        guard
            .alloc_zeroed(bytes, 256)
            .map(Workspace::Pool)
            .map_err(|error| GpuError::Unavailable {
                detail: error.to_string(),
            })
    }

    fn len(buffer: &Workspace) -> u64 {
        match buffer {
            Workspace::Pool(buffer) => buffer.len() as u64,
            Workspace::Device(allocation) => allocation.len(),
        }
    }

    fn too_small(needed: u64, got: u64) -> GpuError {
        GpuError::Unavailable {
            detail: format!(
                "the pool gave a {got}-byte cuTENSOR workspace to a plan created with {needed}"
            ),
        }
    }
}

/// Fail this plan build if a test armed it for this stage; a no-op in a release build.
#[allow(unused_variables)]
fn plan_build_failure(op: &'static str, stage: u64) -> Result<(), GpuError> {
    #[cfg(test)]
    if FAIL_AT
        .compare_exchange(
            stage,
            0,
            std::sync::atomic::Ordering::Relaxed,
            std::sync::atomic::Ordering::Relaxed,
        )
        .is_ok()
    {
        return Err(GpuError::unsupported(
            op,
            format!("injected plan-build failure after stage {stage}"),
        ));
    }
    Ok(())
}

/// A cuTENSOR handle bound to one runtime, with its shape-keyed plan cache.
#[doc(hidden)]
pub struct Cutensor {
    handle: ct::cutensorHandle_t,
    runtime: CudaRuntime,
    plans: HashMap<Vec<i64>, CachedPlan>,
    /// Insertion order of the cached plans, so the oldest plan retires when the cache is full.
    order: std::collections::VecDeque<Vec<i64>>,
    /// Evicted plans in eviction order, each waiting for its event (at most
    /// `MAX_RETIRING_PLANS`).
    retiring: std::collections::VecDeque<RetiringPlan>,
    /// The contraction plans created with less than the library's recommendation, per condition
    /// (#2998). The handle holds no workspace: each call borrows its own from the pool.
    fallbacks: workspace::FallbackLog,
    /// The workspace bytes the most recent contraction borrowed for its call (0 before the
    /// first), reported by the `TENFERRO_CUDA_LIVE_TRACE` trace (#2998).
    workspace_bytes: u64,
    /// The per-contraction trace of `TENFERRO_CUDA_LIVE_TRACE` (#2998): `None` unless the
    /// variable was set when the process first asked, so the steady path pays one branch.
    trace: Option<Box<super::live_trace::StepTrace>>,
    /// The per-contraction device-pool trace of `TENFERRO_CUDA_POOL_TRACE` (#2998):
    /// `None` unless the variable is on.
    pool_trace: Option<Box<super::pool_trace::PoolTrace>>,
    /// How many plans this handle caches, from [`plan_cache_bound`].
    max_cached_plans: usize,
    cold_plans: u64,
    warm_hits: u64,
    library: &'static libloading::Library,
    vtable: Vtable,
}

// SAFETY: a handle carries no submission authority; every call runs inside the owning
// runtime's raw scope on its stream, and the plan cache is used through `&mut self`.
unsafe impl Send for Cutensor {}

impl Cutensor {
    /// Create the handle; the first contraction pays for the library load.
    ///
    /// # Errors
    ///
    /// [`GpuError::Unavailable`] when the library or a compute descriptor cannot be
    /// loaded, and the runtime's typed admission failure.
    pub fn new(runtime: &CudaRuntime) -> Result<Cutensor, GpuError> {
        let library = load_library()?;
        let vtable = Vtable::load(library)?;
        let handle = {
            let mut raw = std::ptr::null_mut();
            // SAFETY: `cutensorCreate` takes no tensor arguments and returns an opaque
            // handle owned by the caller; the scope activates the context it belongs to.
            let status = unsafe {
                runtime
                    .with_raw_locked(Vec::new(), |_raw| (vtable.create)(&mut raw))
                    .map_err(|error| GpuError::Unavailable {
                        detail: error.to_string(),
                    })?
            };
            check(status, "contract", "cutensorCreate")?;
            raw
        };
        let total_memory = runtime.device_info().total_memory_bytes();
        Ok(Cutensor {
            handle,
            max_cached_plans: plan_cache_bound(total_memory),
            runtime: runtime.clone(),
            plans: HashMap::new(),
            order: std::collections::VecDeque::new(),
            retiring: std::collections::VecDeque::new(),
            fallbacks: workspace::FallbackLog::default(),
            workspace_bytes: 0,
            trace: super::live_trace::enabled()
                .then(|| Box::new(super::live_trace::StepTrace::new())),
            pool_trace: super::pool_trace::enabled()
                .then(|| Box::new(super::pool_trace::PoolTrace::new())),
            cold_plans: 0,
            warm_hits: 0,
            library,
            vtable,
        })
    }

    /// Bytes of the contraction workspace the most recent call borrowed from the pool (0 before
    /// the first contraction), for attributing device memory to the library's scratch next to
    /// [`CudaRuntime::stats`](super::CudaRuntime::stats) (#2998). The handle keeps no workspace
    /// between calls: the borrowed bytes go back to the pool once the call is enqueued.
    #[doc(hidden)]
    pub fn workspace_bytes(&self) -> u64 {
        self.workspace_bytes
    }

    /// The number of plans this handle caches before it evicts, from the device's memory.
    #[doc(hidden)]
    pub fn max_cached_plans(&self) -> usize {
        self.max_cached_plans
    }

    /// Plans built so far (the cold count).
    pub fn cold_plans(&self) -> u64 {
        self.cold_plans
    }

    /// Calls served from a cached plan (the warm count).
    pub fn warm_hits(&self) -> u64 {
        self.warm_hits
    }

    /// Number of cached plans.
    pub fn cached_plans(&self) -> usize {
        self.plans.len()
    }

    /// The contraction plans created with less than the library's workspace recommendation, per
    /// condition (#2998).
    #[cfg(test)]
    pub(crate) fn workspace_fallbacks(&self) -> &workspace::FallbackLog {
        &self.fallbacks
    }

    /// Evicted plans still waiting for the stream to pass their last use.
    #[cfg(test)]
    pub(crate) fn retiring_plans(&self) -> usize {
        self.retiring.len()
    }

    /// Execute one contraction, planning it only if its signature is new.
    ///
    /// # Panics
    ///
    /// Only if the plan cache and the workspace it just stored disagree, which is an internal
    /// invariant: the plan is inserted before it is read back.
    ///
    /// # Errors
    ///
    /// [`GpuError::Unsupported`] for operands whose mode, extent and stride lists disagree
    /// or whose signature is already cached with a different workspace, and the library's
    /// typed failure.
    pub fn contract(&mut self, request: &Contraction<'_>) -> Result<(), GpuError> {
        // The one steady-path branch of the `TENFERRO_CUDA_POOL_TRACE` trace (#2998).
        if self.pool_trace.is_none() {
            return self.contract_live_traced(request);
        }
        let before = super::pool_trace::counters(&self.runtime);
        let result = self.contract_live_traced(request);
        if result.is_ok() {
            let after = super::pool_trace::counters(&self.runtime);
            if let Some(trace) = self.pool_trace.as_mut() {
                if trace.record(&before, &after) {
                    // A new reserved peak is rare (the peak only grows), so it is reported
                    // at once: a process that never drops this handle still shows it.
                    if let Some(peak) = trace.peak_reserved() {
                        eprintln!(
                            "tenferro-gpu: {} new reserved peak at step {}: reserved_bytes {} \
                             used_bytes {} free_bytes {}",
                            super::pool_trace::TRACE_ENV,
                            peak.step,
                            peak.reserved_bytes,
                            peak.used_bytes,
                            peak.free_bytes
                        );
                    }
                }
            }
        }
        result
    }

    /// [`Cutensor::contract`] without the `TENFERRO_CUDA_POOL_TRACE` sampling, but with the
    /// `TENFERRO_CUDA_LIVE_TRACE` sampling.
    fn contract_live_traced(&mut self, request: &Contraction<'_>) -> Result<(), GpuError> {
        // The one steady-path branch of the `TENFERRO_CUDA_LIVE_TRACE` trace (#2998).
        if self.trace.is_none() {
            return self.contract_untraced(request);
        }
        let before = self.runtime.stats().live_bytes as u64;
        let result = self.contract_untraced(request);
        if result.is_ok() {
            let after = self.runtime.stats().live_bytes as u64;
            let workspace = self.workspace_bytes;
            if let Some(trace) = self.trace.as_mut() {
                if trace.record(before, after, workspace) {
                    // A new peak is rare (the peak only grows), so it is reported at once:
                    // a process that never drops this handle still shows where it peaked.
                    if let Some(peak) = trace.peak() {
                        eprintln!(
                            "tenferro-gpu: {} new peak at step {}: step_peak_bytes {} \
                             live_bytes {} workspace_bytes {}",
                            super::live_trace::TRACE_ENV,
                            peak.step,
                            peak.step_peak_bytes,
                            peak.live_bytes,
                            peak.workspace_bytes
                        );
                    }
                }
            }
        }
        result
    }

    /// [`Cutensor::contract_live_traced`] without any trace sampling.
    fn contract_untraced(&mut self, request: &Contraction<'_>) -> Result<(), GpuError> {
        for operand in [request.a, request.b, request.d]
            .into_iter()
            .chain(request.c)
        {
            if operand.modes.len() != operand.extents.len()
                || operand.modes.len() != operand.strides.len()
            {
                return Err(GpuError::unsupported(
                    "contract",
                    "an operand's mode, extent and stride lists disagree",
                ));
            }
            // cuTENSOR takes the descriptor rank as a `u32`, and the mode labels the caller
            // builds are `i32`: both must be able to hold this operand's axis count
            // (tenferro-rs #2424). A rank beyond either is refused here rather than truncated.
            if operand.modes.len() > MAX_TENSOR_MODES {
                return Err(GpuError::unsupported(
                    "contract",
                    format!(
                        "a contraction operand has {} modes; the cuTENSOR descriptor rank \
                         supports at most {MAX_TENSOR_MODES}",
                        operand.modes.len()
                    ),
                ));
            }
        }
        let signature = signature_of(request);
        if self.plans.contains_key(&signature) {
            self.warm_hits += 1;
        } else {
            let plan = self.build_plan(request)?;
            self.insert_plan(signature.clone(), plan)?;
        }
        let cached = self.plans.get(&signature).expect("plan inserted above");
        let (a, b, c, d) = (
            request.a.buffer,
            request.b.buffer,
            request.c.map(|operand| operand.buffer),
            request.d.buffer,
        );
        let plan = cached.plan;
        let workspace_bytes = cached.workspace_bytes;
        self.workspace_bytes = workspace_bytes;
        let handle = self.handle;
        if request.c.is_none() && request.beta != (0.0, 0.0) {
            return Err(GpuError::unsupported(
                "contract",
                "a non-zero beta needs an addend operand",
            ));
        }
        let alpha = Contraction::coefficient(request.dtype, request.alpha)?;
        let beta = Contraction::coefficient(request.dtype, request.beta)?;
        let vtable = &self.vtable;
        let runtime = &self.runtime;
        // The workspace is borrowed from the pool for this one call and dropped when the call
        // has been enqueued, which enqueues its release after the contraction on the same
        // stream (#2998): the handle keeps none between calls.
        workspace::run_with_workspace(&mut RuntimePool(runtime), workspace_bytes, |workspace| {
            let mut resources = vec![
                RawResource::Buffer(a),
                RawResource::Buffer(b),
                RawResource::Buffer(d),
            ];
            if let Some(Workspace::Pool(workspace)) = workspace {
                resources.push(RawResource::Buffer(workspace));
            }
            if let Some(c) = c {
                resources.push(RawResource::Buffer(c));
            }
            // SAFETY: the raw scope registered every operand and a pool workspace in this
            // runtime, so the addresses belong to it and stay alive until the scope's
            // completion; a device-allocator workspace is mapped on this runtime's device and
            // is reused only by later work on this stream, or unmapped only after the stream
            // was synchronized; the workspace holds at least the plan's limit
            // (`run_with_workspace` checked it), or is null for a zero limit, which cuTENSOR
            // accepts; the coefficients are live stack values in host pointer mode.
            unsafe {
                runtime
                    .with_raw_locked(resources, |raw| {
                        let address = |buffer: &DeviceBuffer| -> Result<*mut c_void, GpuError> {
                            raw.device_ptr(buffer)
                                .map(|value| value as usize as *mut c_void)
                                .map_err(|error| GpuError::Unavailable {
                                    detail: error.to_string(),
                                })
                        };
                        let (a, b, d) = (address(a)?, address(b)?, address(d)?);
                        // Without an addend the plan's C descriptor is the destination, so the
                        // execution passes the destination pointer too; `beta` is zero, which
                        // cuTENSOR guarantees never reads C.
                        let c_ptr = match c {
                            Some(c) => address(c)?,
                            None => d,
                        };
                        let workspace_ptr = match workspace {
                            Some(Workspace::Pool(workspace)) => address(workspace)?,
                            Some(Workspace::Device(allocation)) => {
                                allocation.address() as usize as *mut c_void
                            }
                            None => std::ptr::null_mut(),
                        };
                        let stream = raw.stream() as usize as ct::cudaStream_t;
                        (vtable.contract)(
                            handle,
                            plan,
                            alpha.as_ptr(),
                            a,
                            b,
                            beta.as_ptr(),
                            c_ptr,
                            d,
                            workspace_ptr,
                            workspace_bytes,
                            stream,
                        )
                        .pipe(check_vendor("contract", "cutensorContract"))
                    })
                    .map_err(|error| GpuError::Unavailable {
                        detail: error.to_string(),
                    })?
            }
        })
    }

    /// Execute one permutation, planning it only if its signature is new.
    ///
    /// # Panics
    ///
    /// Only if the plan cache and the plan it just stored disagree, which is an internal
    /// invariant: the plan is inserted before it is read back.
    ///
    /// # Errors
    ///
    /// [`PermuteFailure::Unusable`] when the request cannot be planned at all — the operands'
    /// lists disagree, a descriptor or the plan is refused, or the plan cache cannot retire an
    /// entry — and [`PermuteFailure::Submitted`] when the planned call failed.
    pub fn permute(&mut self, request: &Permutation<'_>) -> Result<(), PermuteFailure> {
        for operand in [request.input, request.output] {
            if operand.modes.len() != operand.extents.len()
                || operand.modes.len() != operand.strides.len()
            {
                return Err(PermuteFailure::Unusable(GpuError::unsupported(
                    "permute",
                    "an operand's mode, extent and stride lists disagree",
                )));
            }
            if operand.modes.len() > MAX_TENSOR_MODES {
                return Err(PermuteFailure::Unusable(GpuError::unsupported(
                    "permute",
                    format!(
                        "a permutation operand has {} modes; the cuTENSOR descriptor rank \
                         supports at most {MAX_TENSOR_MODES}",
                        operand.modes.len()
                    ),
                )));
            }
        }
        let signature = permutation_signature_of(request);
        if self.plans.contains_key(&signature) {
            self.warm_hits += 1;
        } else {
            let plan = self
                .build_permutation_plan(request)
                .map_err(PermuteFailure::Unusable)?;
            self.insert_plan(signature.clone(), plan)
                .map_err(PermuteFailure::Unusable)?;
        }
        let cached = self.plans.get(&signature).expect("plan inserted above");
        let plan = cached.plan;
        let handle = self.handle;
        let alpha = Contraction::coefficient(request.dtype, (1.0, 0.0))
            .map_err(PermuteFailure::Unusable)?;
        let offset = request.input_offset_bytes as usize;
        let vtable = &self.vtable;
        let resources = vec![
            RawResource::Buffer(request.input.buffer),
            RawResource::Buffer(request.output.buffer),
        ];
        // SAFETY: the raw scope registered both operands in this runtime, so the addresses
        // belong to it and stay alive until the scope's completion; the coefficient is a live
        // host value and the library runs in host pointer mode.
        let submitted = unsafe {
            self.runtime
                .with_raw_locked(resources, |raw| {
                    let address = |buffer: &DeviceBuffer| -> Result<usize, GpuError> {
                        raw.device_ptr(buffer)
                            .map(|value| value as usize)
                            .map_err(|error| GpuError::Unavailable {
                                detail: error.to_string(),
                            })
                    };
                    let input = (address(request.input.buffer)? + offset) as *const c_void;
                    let output = address(request.output.buffer)? as *mut c_void;
                    let stream = raw.stream() as usize as ct::cudaStream_t;
                    (vtable.permute)(handle, plan, alpha.as_ptr(), input, output, stream)
                        .pipe(check_vendor("permute", "cutensorPermute"))
                })
                .map_err(|error| {
                    PermuteFailure::Unusable(GpuError::Unavailable {
                        detail: error.to_string(),
                    })
                })?
        };
        // The scope ran the call, so a failure here is the library's answer to a planned
        // permutation rather than a request it could not plan.
        submitted.map_err(PermuteFailure::Submitted)
    }

    /// Insert a freshly built plan, retiring the oldest one when the cache is full.
    ///
    /// Takes ownership of `plan`: every error path destroys it, because a plan the cache never
    /// holds would otherwise leave its descriptors, operation, preference and plan behind.
    fn insert_plan(&mut self, signature: Vec<i64>, plan: CachedPlan) -> Result<(), GpuError> {
        // Plans evicted earlier whose last use the stream has passed are destroyed now.
        self.reap_retired();
        // A varying shape would otherwise retain one plan per shape for the lifetime of the
        // engine; the oldest retires instead.
        if self.order.len() >= self.max_cached_plans {
            if let Some(oldest) = self.order.pop_front() {
                if let Some(evicted) = self.plans.remove(&oldest) {
                    // The plan's handles are native resources: an evicted plan has to be
                    // destroyed, or a varying-shape workload leaks one bundle per shape.
                    // Nothing queued may still use it, so it waits for an event recorded after
                    // its last launch instead of draining the stream (#2706). Only when no
                    // event can be recorded is the stream drained, as before; a drain that
                    // fails leaves the evicted plan untouched, since destroying it under a
                    // running stream is worse than keeping it: put it back and drop the plan
                    // this call was asked to insert, which nothing has run against.
                    if let Err(evicted) = self.retire_after_queued_work(evicted) {
                        if let Err(error) = self.runtime.synchronize() {
                            self.plans.insert(oldest.clone(), evicted);
                            self.order.push_front(oldest);
                            self.destroy_plan(plan);
                            return Err(GpuError::Unavailable {
                                detail: error.to_string(),
                            });
                        }
                        self.destroy_plan(evicted);
                    }
                }
            }
        }
        self.plans.insert(signature.clone(), plan);
        self.order.push_back(signature);
        self.cold_plans += 1;
        Ok(())
    }

    /// Queue `evicted` behind an event recorded on the stream now, after its last launch.
    ///
    /// Returns the plan back when no event could be created or recorded, so the caller can fall
    /// back to a stream drain. When `MAX_RETIRING_PLANS` plans are already waiting, the oldest is
    /// waited for first; a failure there also hands the plan back.
    fn retire_after_queued_work(&mut self, evicted: CachedPlan) -> Result<(), CachedPlan> {
        use cudarc::driver::sys;
        if self.retiring.len() >= MAX_RETIRING_PLANS && !self.wait_oldest_retiring() {
            return Err(evicted);
        }
        let mut event: sys::CUevent = std::ptr::null_mut();
        // SAFETY: the scope activates this runtime's context and hands out its own stream; the
        // event is created here and owned by the queue entry (or destroyed below), and recording
        // it neither reads nor writes an operand.
        let recorded = unsafe {
            self.runtime.with_raw_locked(Vec::new(), |raw| {
                if sys::cuEventCreate(
                    &mut event,
                    sys::CUevent_flags::CU_EVENT_DISABLE_TIMING as u32,
                ) != sys::CUresult::CUDA_SUCCESS
                {
                    event = std::ptr::null_mut();
                    return false;
                }
                let stream = raw.stream() as usize as sys::CUstream;
                if sys::cuEventRecord(event, stream) != sys::CUresult::CUDA_SUCCESS {
                    let _ = sys::cuEventDestroy_v2(event);
                    event = std::ptr::null_mut();
                    return false;
                }
                true
            })
        };
        if !matches!(recorded, Ok(true)) {
            if !event.is_null() {
                self.destroy_event(event);
            }
            return Err(evicted);
        }
        self.retiring.push_back(RetiringPlan {
            plan: evicted,
            event,
        });
        Ok(())
    }

    /// Destroy the evicted plans whose event has completed, oldest first.
    ///
    /// The events sit on one stream in eviction order, so the first one still pending ends the
    /// scan. A query that reports a failure also ends it: the plan stays queued, and the failure
    /// surfaces at the stream's next observation rather than here.
    fn reap_retired(&mut self) {
        while let Some(front) = self.retiring.front() {
            if self.query_event(front.event) != Some(true) {
                break;
            }
            let retired = self.retiring.pop_front().expect("front checked above");
            self.destroy_event(retired.event);
            self.destroy_plan(retired.plan);
        }
    }

    /// Wait for the oldest evicted plan's event, then destroy it. Work queued after the event
    /// keeps running; only the host waits. Returns `false`, keeping the plan, if the event
    /// reports a failure.
    fn wait_oldest_retiring(&mut self) -> bool {
        let Some(front) = self.retiring.front() else {
            return true;
        };
        let event = front.event;
        // Polled rather than `cuEventSynchronize`d: a synchronising call is where the allocation
        // pool hands idle memory above its release threshold back to the driver (#2706).
        loop {
            match self.query_event(event) {
                Some(true) => break,
                Some(false) => std::thread::yield_now(),
                None => return false,
            }
        }
        let retired = self.retiring.pop_front().expect("front checked above");
        self.destroy_event(retired.event);
        self.destroy_plan(retired.plan);
        true
    }

    /// `Some(true)` once `event` has completed, `Some(false)` while it is pending, and `None`
    /// when the query fails.
    fn query_event(&self, event: cudarc::driver::sys::CUevent) -> Option<bool> {
        use cudarc::driver::sys;
        // SAFETY: the event belongs to this runtime's context, which the scope activates; a query
        // touches no operand.
        let status = unsafe {
            self.runtime
                .with_raw_locked(Vec::new(), |_raw| sys::cuEventQuery(event))
                .ok()?
        };
        match status {
            sys::CUresult::CUDA_SUCCESS => Some(true),
            sys::CUresult::CUDA_ERROR_NOT_READY => Some(false),
            _ => None,
        }
    }

    /// Destroy an event this handle created.
    fn destroy_event(&self, event: cudarc::driver::sys::CUevent) {
        // SAFETY: the event was created in this runtime's context and is destroyed once; the
        // driver defers the release of an event that is still pending.
        unsafe {
            let _ = self.runtime.with_raw_locked(Vec::new(), |_raw| {
                let _ = cudarc::driver::sys::cuEventDestroy_v2(event);
            });
        }
    }

    fn build_permutation_plan(
        &mut self,
        request: &Permutation<'_>,
    ) -> Result<CachedPlan, GpuError> {
        let handle = self.handle;
        let data_type = data_type_of(request.dtype)?;
        let compute = self.compute_descriptor(request.dtype)?;
        let vtable = &self.vtable;
        let mut build = PlanBuild::new(&self.runtime, vtable);
        let resources = vec![
            RawResource::Buffer(request.input.buffer),
            RawResource::Buffer(request.output.buffer),
        ];
        let workspace_bytes = {
            // SAFETY: the descriptors and the operation descriptor are created from the
            // caller's signature and destroyed by `build` (or handed to the plan cache); the
            // raw scope activates the context the handle belongs to.
            unsafe {
                self.runtime
                    .with_raw_locked(resources, |_raw| {
                        for (index, operand) in
                            [request.input, request.output].into_iter().enumerate()
                        {
                            let mut descriptor = std::ptr::null_mut();
                            check(
                                (vtable.create_tensor_descriptor)(
                                    handle,
                                    &mut descriptor,
                                    operand.modes.len() as u32,
                                    operand.extents.as_ptr(),
                                    operand.strides.as_ptr(),
                                    data_type,
                                    // 16-byte vectorisation: every tenferro allocation is at
                                    // least 256-byte aligned (t4a-cuda-runtime's allocator),
                                    // and a routed view's base keeps 16.
                                    16,
                                ),
                                "permute",
                                "cutensorCreateTensorDescriptor",
                            )?;
                            build.set_descriptor(index, descriptor);
                            plan_build_failure("permute", 1)?;
                        }
                        plan_build_failure("permute", 2)?;
                        let mut operation = std::ptr::null_mut();
                        check(
                            (vtable.create_permutation)(
                                handle,
                                &mut operation,
                                build.descriptors[0],
                                request.input.modes.as_ptr(),
                                ct::cutensorOperator_t::CUTENSOR_OP_IDENTITY,
                                build.descriptors[1],
                                request.output.modes.as_ptr(),
                                compute,
                            ),
                            "permute",
                            "cutensorCreatePermutation",
                        )?;
                        build.set_operation(operation);
                        plan_build_failure("permute", 3)?;
                        let mut preference = std::ptr::null_mut();
                        check(
                            (vtable.create_plan_preference)(
                                handle,
                                &mut preference,
                                ct::cutensorAlgo_t::CUTENSOR_ALGO_DEFAULT,
                                ct::cutensorJitMode_t::CUTENSOR_JIT_MODE_NONE,
                            ),
                            "permute",
                            "cutensorCreatePlanPreference",
                        )?;
                        build.set_preference(preference);
                        let mut workspace_bytes = 0u64;
                        check(
                            (vtable.estimate_workspace_size)(
                                handle,
                                build.operation,
                                build.preference,
                                ct::cutensorWorksizePreference_t::CUTENSOR_WORKSPACE_DEFAULT,
                                &mut workspace_bytes,
                            ),
                            "permute",
                            "cutensorEstimateWorkspaceSize",
                        )?;
                        Ok(workspace_bytes)
                    })
                    .map_err(|error| GpuError::Unavailable {
                        detail: error.to_string(),
                    })?
            }
        }?;
        {
            let mut plan = std::ptr::null_mut();
            // SAFETY: the handle and the operation descriptor are live, and the workspace limit
            // was estimated for exactly this descriptor and preference. `cutensorPermute` takes
            // no workspace pointer, so the estimate is only what the plan is allowed to plan
            // with (the same limit the benchmark's cuTENSOR arm passes); nothing is allocated or
            // registered for it here.
            let status = unsafe {
                self.runtime
                    .with_raw_locked(Vec::new(), |_raw| {
                        (vtable.create_plan)(
                            handle,
                            &mut plan,
                            build.operation,
                            build.preference,
                            workspace_bytes,
                        )
                    })
                    .map_err(|error| GpuError::Unavailable {
                        detail: error.to_string(),
                    })?
            };
            check(status, "permute", "cutensorCreatePlan")?;
            build.set_plan(plan);
        }
        plan_build_failure("permute", 4)?;
        Ok(build.into_cached(workspace_bytes))
    }

    fn build_plan(&mut self, request: &Contraction<'_>) -> Result<CachedPlan, GpuError> {
        let handle = self.handle;
        let dtype = request.dtype;
        // cuTENSOR rejects CONJ for real scalars, whose conjugation is the identity.
        let is_complex = matches!(dtype, DType::C32 | DType::C64);
        let data_type = data_type_of(dtype)?;
        let compute = self.compute_descriptor(dtype)?;
        let vtable = &self.vtable;
        let mut operands: [Option<Operand<'_>>; 4] =
            [Some(request.a), Some(request.b), request.c, Some(request.d)];
        let mut build = PlanBuild::new(&self.runtime, vtable);
        let (a_buffer, b_buffer, d_buffer) = (request.a.buffer, request.b.buffer, request.d.buffer);
        let mut resources = vec![
            RawResource::Buffer(a_buffer),
            RawResource::Buffer(b_buffer),
            RawResource::Buffer(d_buffer),
        ];
        if let Some(c) = request.c {
            resources.push(RawResource::Buffer(c.buffer));
        }
        // The memory the pool and the device can supply now, read before the raw scope takes the
        // submission lock (the pool's counters need it too). It bounds the plan's workspace only
        // when the library's recommendation does not fit it (#2998).
        // With the device allocator on, its mapped-but-free and idle chunks can serve the
        // workspace too (#3030).
        let available = workspace::available_bytes(&super::pool_trace::counters(&self.runtime))
            .map(|available| {
                self.runtime
                    .device_alloc_stats()
                    .map_or(available, |stats| {
                        available.saturating_add(
                            stats
                                .mapped_bytes
                                .saturating_sub(stats.used_bytes)
                                .saturating_add(stats.idle_chunk_bytes),
                        )
                    })
            });
        let limit = {
            // SAFETY: descriptors and the operation descriptor are created from the
            // caller's signature and destroyed with the cached plan; the raw scope
            // activates the context the handle belongs to.
            unsafe {
                self.runtime
                    .with_raw_locked(resources, |_raw| {
                        for (index, operand) in operands.iter_mut().enumerate() {
                            let Some(operand) = operand else { continue };
                            let mut descriptor = std::ptr::null_mut();
                            check(
                                (vtable.create_tensor_descriptor)(
                                    handle,
                                    &mut descriptor,
                                    operand.modes.len() as u32,
                                    operand.extents.as_ptr(),
                                    operand.strides.as_ptr(),
                                    data_type,
                                    // 16-byte vectorisation: every tenferro allocation is at
                                    // least 256-byte aligned (t4a-cuda-runtime's allocator).
                                    16,
                                ),
                                "contract",
                                "cutensorCreateTensorDescriptor",
                            )?;
                            build.set_descriptor(index, descriptor);
                        }
                        let [desc_a, desc_b, desc_c, desc_d] = build.descriptors;
                        let mode = |operand: &Operand<'_>| operand.modes.as_ptr();
                        // A contraction without an addend passes the destination as C: both
                        // cuTENSOR and the BLAS family guarantee that a zero `beta` never reads
                        // C, and this version rejects a null C descriptor outright.
                        let (c_modes, c_desc) = match request.c {
                            Some(c) => (mode(&c), desc_c),
                            None => (mode(&request.d), desc_d),
                        };
                        let mut operation = std::ptr::null_mut();
                        check(
                            (vtable.create_contraction)(
                                handle,
                                &mut operation,
                                desc_a,
                                mode(&request.a),
                                if request.conj_a && is_complex {
                                    ct::cutensorOperator_t::CUTENSOR_OP_CONJ
                                } else {
                                    ct::cutensorOperator_t::CUTENSOR_OP_IDENTITY
                                },
                                desc_b,
                                mode(&request.b),
                                if request.conj_b && is_complex {
                                    ct::cutensorOperator_t::CUTENSOR_OP_CONJ
                                } else {
                                    ct::cutensorOperator_t::CUTENSOR_OP_IDENTITY
                                },
                                c_desc,
                                c_modes,
                                ct::cutensorOperator_t::CUTENSOR_OP_IDENTITY,
                                desc_d,
                                mode(&request.d),
                                compute,
                            ),
                            "contract",
                            "cutensorCreateContraction",
                        )?;
                        build.set_operation(operation);
                        let mut preference = std::ptr::null_mut();
                        check(
                            (vtable.create_plan_preference)(
                                handle,
                                &mut preference,
                                ct::cutensorAlgo_t::CUTENSOR_ALGO_DEFAULT,
                                ct::cutensorJitMode_t::CUTENSOR_JIT_MODE_NONE,
                            ),
                            "contract",
                            "cutensorCreatePlanPreference",
                        )?;
                        build.set_preference(preference);
                        let mut recommended = 0u64;
                        let status = (vtable.estimate_workspace_size)(
                            handle,
                            build.operation,
                            build.preference,
                            ct::cutensorWorksizePreference_t::CUTENSOR_WORKSPACE_DEFAULT,
                            &mut recommended,
                        );
                        let recommended = if take_no_recommendation() {
                            Err("injected: no recommendation".to_owned())
                        } else {
                            check(status, "contract", "cutensorEstimateWorkspaceSize")
                                .map(|()| recommended)
                                .map_err(|error| error.to_string())
                        };
                        // The minimum is asked only when the plan cannot have the
                        // recommendation: without one, or when it does not fit `available`.
                        workspace::plan_limit(
                            recommended,
                            || {
                                let mut minimum = 0u64;
                                check(
                                    (vtable.estimate_workspace_size)(
                                        handle,
                                        build.operation,
                                        build.preference,
                                        ct::cutensorWorksizePreference_t::CUTENSOR_WORKSPACE_MIN,
                                        &mut minimum,
                                    ),
                                    "contract",
                                    "cutensorEstimateWorkspaceSize",
                                )
                                .map(|()| minimum)
                            },
                            available,
                        )
                    })
                    .map_err(|error| GpuError::Unavailable {
                        detail: error.to_string(),
                    })?
            }
        }?;
        // A plan that did not get the recommendation says why, in the handle's counts and, with
        // `TENFERRO_CUDA_POOL_TRACE` on, on stderr as it happens.
        self.fallbacks.record(&limit);
        if limit.fallback.is_some() && self.pool_trace.is_some() {
            eprintln!("{}", workspace::trace_line(self.cold_plans, &limit));
        }
        let limit_bytes = limit.bytes;
        let handle = self.handle;
        let workspace_bytes = {
            let mut plan = std::ptr::null_mut();
            let vtable = &self.vtable;
            // SAFETY: the handle and the operation descriptor are live, and the limit is at
            // least the library's minimum whenever it is below the recommendation. Creating a
            // plan reads no workspace: each call borrows the plan's requirement afterwards.
            let status = unsafe {
                self.runtime
                    .with_raw_locked(Vec::new(), |_raw| {
                        (vtable.create_plan)(
                            handle,
                            &mut plan,
                            build.operation,
                            build.preference,
                            limit_bytes,
                        )
                    })
                    .map_err(|error| GpuError::Unavailable {
                        detail: error.to_string(),
                    })?
            };
            check(status, "contract", "cutensorCreatePlan")?;
            build.set_plan(plan);
            // The limit was an estimate made before the plan chose its kernel; the created plan
            // reports what it needs, and each call borrows that (#3030).
            let mut required = 0u64;
            // SAFETY: the handle and the plan are live; `CUTENSOR_PLAN_REQUIRED_WORKSPACE` is a
            // `uint64_t`, and the buffer is one `u64` of exactly that size.
            let required = unsafe {
                self.runtime
                    .with_raw_locked(Vec::new(), |_raw| {
                        (vtable.plan_get_attribute)(
                            handle,
                            plan,
                            ct::cutensorPlanAttribute_t::CUTENSOR_PLAN_REQUIRED_WORKSPACE,
                            (&mut required as *mut u64).cast::<c_void>(),
                            std::mem::size_of::<u64>(),
                        )
                    })
                    .map_err(|error| error.to_string())
                    .and_then(|status| {
                        check(status, "contract", "cutensorPlanGetAttribute")
                            .map_err(|error| error.to_string())
                    })
                    .map(|()| required)
            };
            workspace::call_bytes(limit_bytes, required)
        };
        Ok(build.into_cached(workspace_bytes))
    }

    fn compute_descriptor(
        &self,
        dtype: DType,
    ) -> Result<ct::cutensorComputeDescriptor_t, GpuError> {
        let symbol: &[u8] = match dtype {
            DType::F32 | DType::C32 => b"CUTENSOR_COMPUTE_DESC_32F\0",
            DType::F64 | DType::C64 => b"CUTENSOR_COMPUTE_DESC_64F\0",
            other => {
                let _ = other;
                return Err(GpuError::unsupported(
                    "contract",
                    "cuTENSOR serves F32, F64, C32 and C64 here",
                ));
            }
        };
        // SAFETY: `CUTENSOR_COMPUTE_DESC_*` are exported as process-lifetime data whose
        // pointee is the descriptor value cuTENSOR expects; the library outlives the
        // handle, so the read copies a value that stays valid.
        unsafe {
            let holder = self
                .library
                .get::<*const ct::cutensorComputeDescriptor_t>(symbol)
                .map_err(|error| GpuError::Unavailable {
                    detail: format!("{}: {error}", String::from_utf8_lossy(symbol)),
                })?;
            let pointee = *holder;
            if pointee.is_null() {
                return Err(GpuError::Unavailable {
                    detail: format!(
                        "{} resolved to a null descriptor",
                        String::from_utf8_lossy(symbol)
                    ),
                });
            }
            Ok(std::ptr::read(pointee))
        }
    }
}

impl Cutensor {
    /// Destroy one plan's native resources, including the descriptors it owns.
    fn destroy_plan(&self, cached: CachedPlan) {
        // SAFETY: the raw scope activates the context the plan belongs to, and the caller proved
        // nothing still reads it.
        unsafe {
            let _ = self.runtime.with_raw_locked(Vec::new(), |_raw| {
                let _ = (self.vtable.destroy_plan)(cached.plan);
                let _ = (self.vtable.destroy_plan_preference)(cached.preference);
                let _ = (self.vtable.destroy_operation_descriptor)(cached.operation);
                for descriptor in cached.descriptors {
                    if !descriptor.is_null() {
                        let _ = (self.vtable.destroy_tensor_descriptor)(descriptor);
                    }
                }
            });
        }
    }
}

impl Drop for Cutensor {
    fn drop(&mut self) {
        let handle = self.handle;
        let plans: Vec<CachedPlan> = self.plans.drain().map(|(_, plan)| plan).collect();
        let retiring: Vec<RetiringPlan> = self.retiring.drain(..).collect();
        self.runtime.synchronize_best_effort();
        for cached in plans {
            self.destroy_plan(cached);
        }
        for retired in retiring {
            self.destroy_event(retired.event);
            self.destroy_plan(retired.plan);
        }
        // SAFETY: the runtime was synchronised first, so nothing still uses the handle; the scope
        // activates the context it belongs to. The handle holds no workspace: every call's was
        // released in stream order when that call was enqueued.
        unsafe {
            let _ = self.runtime.with_raw_locked(Vec::new(), |_raw| {
                let _ = (self.vtable.destroy)(handle);
            });
        }
    }
}

fn data_type_of(dtype: DType) -> Result<ct::cudaDataType_t, GpuError> {
    Ok(match dtype {
        DType::F32 => ct::cudaDataType_t::CUDA_R_32F,
        DType::F64 => ct::cudaDataType_t::CUDA_R_64F,
        DType::C32 => ct::cudaDataType_t::CUDA_C_32F,
        DType::C64 => ct::cudaDataType_t::CUDA_C_64F,
        other => {
            let _ = other;
            return Err(GpuError::unsupported(
                "contract",
                "cuTENSOR serves F32, F64, C32 and C64 here",
            ));
        }
    })
}

/// The plan cache key: dtype, then every operand's modes, extents and strides.
fn signature_of(request: &Contraction<'_>) -> Vec<i64> {
    let mut key = Vec::with_capacity(64);
    key.push(dtype_tag(request.dtype));
    key.push(i64::from(request.conj_a));
    key.push(i64::from(request.conj_b));
    for operand in [Some(request.a), Some(request.b), request.c, Some(request.d)] {
        let Some(operand) = operand else {
            key.push(-1);
            continue;
        };
        key.push(operand.modes.len() as i64);
        key.extend(operand.modes.iter().map(|mode| i64::from(*mode)));
        key.extend_from_slice(operand.extents);
        key.extend_from_slice(operand.strides);
    }
    key
}

/// The dtype tag a plan key starts with; a permutation key reserves `-1` in front of it.
fn dtype_tag(dtype: DType) -> i64 {
    match dtype {
        DType::F32 => 1,
        DType::F64 => 2,
        DType::C32 => 3,
        DType::C64 => 4,
        other => {
            let _ = other;
            0
        }
    }
}

/// The plan cache key of a permutation: a reserved leading `-1` (a contraction key starts with a
/// non-negative dtype tag), then the dtype and every operand's modes, extents and strides.
fn permutation_signature_of(request: &Permutation<'_>) -> Vec<i64> {
    let mut key = vec![-1, dtype_tag(request.dtype)];
    for operand in [request.input, request.output] {
        key.push(operand.modes.len() as i64);
        key.extend(operand.modes.iter().map(|mode| i64::from(*mode)));
        key.extend_from_slice(operand.extents);
        key.extend_from_slice(operand.strides);
    }
    key
}

fn load_library() -> Result<&'static libloading::Library, GpuError> {
    static LIBRARY: std::sync::OnceLock<Result<libloading::Library, String>> =
        std::sync::OnceLock::new();
    let loaded = LIBRARY.get_or_init(|| {
        let paths: Vec<String> = match std::env::var("TENFERRO_CUTENSOR_PATH") {
            Ok(value) => value
                .split(':')
                .filter(|part| !part.is_empty())
                .map(String::from)
                .collect(),
            Err(_) => DEFAULT_PATHS.iter().map(|path| path.to_string()).collect(),
        };
        let mut failures = Vec::new();
        for path in paths {
            // SAFETY: loading a vendor library runs its initialisers; cuTENSOR's are
            // self-contained and the handle is created in the caller's context.
            match unsafe { libloading::Library::new(&path) } {
                Ok(library) => return Ok(library),
                Err(error) => failures.push(format!("{path}: {error}")),
            }
        }
        Err(failures.join("; "))
    });
    loaded.as_ref().map_err(|detail| GpuError::Unavailable {
        detail: detail.clone(),
    })
}

mod workspace;

#[cfg(test)]
mod tests;
