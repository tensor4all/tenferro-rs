//! cuTENSOR contraction on the runtime's own stream, with shape-keyed plans.
//!
//! The handle is created once per runtime. A contraction's plan and its workspace limit depend
//! only on its descriptor signature — dtype, modes, extents and strides — so the plan is cached
//! by exactly that signature: the first call with a signature pays descriptor creation, the
//! workspace estimate and the plan build (a *cold* plan), and every later call with the
//! same signature reuses it (a *warm* hit). A warm plan runs no cuTENSOR planning work at
//! all, which is what U3's "zero compile, zero planning on the warm path" invariant needs
//! from the vendor side. The workspace buffer itself is not cached: each call allocates one
//! from the runtime's active allocator (default `CachingAllocator`, or `CUmemoryPool` under
//! `TENFERRO_CUDA_ALLOCATOR=pool`) and releases it in stream order (`workspace`).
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

/// One contraction operand's layout without its device buffer: modes, extents and element strides.
#[derive(Debug, Clone, Copy)]
pub(crate) struct OperandLayout<'a> {
    /// Mode label per dimension, as cuTENSOR indexes them.
    pub(crate) modes: &'a [i32],
    /// Extent per dimension.
    pub(crate) extents: &'a [i64],
    /// Element stride per dimension.
    pub(crate) strides: &'a [i64],
}

impl<'a> Operand<'a> {
    /// The buffer-independent layout of this operand.
    fn layout(self) -> OperandLayout<'a> {
        OperandLayout {
            modes: self.modes,
            extents: self.extents,
            strides: self.strides,
        }
    }
}

/// The buffer-independent geometry of a contraction: everything plan validation, signature
/// hashing, and cuTENSOR plan construction read.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ContractionDescriptor<'a> {
    pub(crate) dtype: DType,
    pub(crate) a: OperandLayout<'a>,
    pub(crate) b: OperandLayout<'a>,
    pub(crate) c: Option<OperandLayout<'a>>,
    pub(crate) d: OperandLayout<'a>,
    pub(crate) conj_a: bool,
    pub(crate) conj_b: bool,
}

/// An allocating contraction `d = alpha * a * b + beta * c`: the destination layout is known up
/// front, while its device buffer is allocated only after the plan's workspace has been borrowed
/// (#2998, #3030).
#[derive(Debug, Clone, Copy)]
pub(crate) struct AllocatingContraction<'a> {
    /// Dtype of all operands.
    pub(crate) dtype: DType,
    /// Left operand.
    pub(crate) a: Operand<'a>,
    /// Right operand.
    pub(crate) b: Operand<'a>,
    /// Whether the cuTENSOR plan carries a C descriptor matching `d` (used by accumulation paths
    /// with `beta == 0` so the plan signature matches a pre-allocated addend).
    pub(crate) c_is_d: bool,
    /// Destination layout; the destination buffer itself is allocated inside `contract_allocating`
    /// after borrowing the workspace.
    pub(crate) d: OperandLayout<'a>,
    /// Byte size of the destination buffer to allocate after borrowing the workspace; subtracted
    /// from `available_bytes` when estimating a cold plan's workspace limit.
    pub(crate) output_bytes: u64,
    /// Scale of the product, as `(re, im)`.
    pub(crate) alpha: (f64, f64),
    /// Scale of the addend, as `(re, im)`; non-zero requires `c_is_d`.
    pub(crate) beta: (f64, f64),
    /// Whether the left operand is conjugated.
    pub(crate) conj_a: bool,
    /// Whether the right operand is conjugated.
    pub(crate) conj_b: bool,
}

impl<'a> Contraction<'a> {
    /// The buffer-independent descriptor of this contraction.
    pub(crate) fn descriptor(&self) -> ContractionDescriptor<'a> {
        ContractionDescriptor {
            dtype: self.dtype,
            a: self.a.layout(),
            b: self.b.layout(),
            c: self.c.map(Operand::layout),
            d: self.d.layout(),
            conj_a: self.conj_a,
            conj_b: self.conj_b,
        }
    }
}

impl<'a> AllocatingContraction<'a> {
    /// The buffer-independent descriptor of this allocating contraction.
    pub(crate) fn descriptor(&self) -> ContractionDescriptor<'a> {
        ContractionDescriptor {
            dtype: self.dtype,
            a: self.a.layout(),
            b: self.b.layout(),
            c: self.c_is_d.then_some(self.d),
            d: self.d,
            conj_a: self.conj_a,
            conj_b: self.conj_b,
        }
    }
}

/// Everything resolved before borrowing the workspace and launching `cutensorContract`.
struct PreparedContraction {
    plan: ct::cutensorPlan_t,
    workspace_bytes: u64,
    alpha: Coefficient,
    beta: Coefficient,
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

/// One native cuTENSOR handle released during plan teardown.
enum NativeHandle {
    Plan(ct::cutensorPlan_t),
    Preference(ct::cutensorPlanPreference_t),
    Operation(ct::cutensorOperationDescriptor_t),
    Descriptor(ct::cutensorTensorDescriptor_t),
}

/// Native cuTENSOR handles belonging to one plan (in progress or cached).
struct PlanHandles {
    descriptors: [ct::cutensorTensorDescriptor_t; 4],
    operation: ct::cutensorOperationDescriptor_t,
    preference: ct::cutensorPlanPreference_t,
    plan: ct::cutensorPlan_t,
}

impl PlanHandles {
    fn empty() -> PlanHandles {
        PlanHandles {
            descriptors: [std::ptr::null_mut(); 4],
            operation: std::ptr::null_mut(),
            preference: std::ptr::null_mut(),
            plan: std::ptr::null_mut(),
        }
    }

    fn is_empty(&self) -> bool {
        self.plan.is_null()
            && self.preference.is_null()
            && self.operation.is_null()
            && self.descriptors.iter().all(|handle| handle.is_null())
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

    /// Destroy every non-null handle in reverse dependency order (`plan`, `preference`,
    /// `operation`, then each tensor descriptor), clearing each slot and retiring it in the
    /// thread-local handle counters.
    fn destroy_with(&mut self, mut destroy: impl FnMut(NativeHandle)) {
        let plan = std::mem::replace(&mut self.plan, std::ptr::null_mut());
        if !plan.is_null() {
            destroy(NativeHandle::Plan(plan));
            live::retire();
        }
        let preference = std::mem::replace(&mut self.preference, std::ptr::null_mut());
        if !preference.is_null() {
            destroy(NativeHandle::Preference(preference));
            live::retire();
        }
        let operation = std::mem::replace(&mut self.operation, std::ptr::null_mut());
        if !operation.is_null() {
            destroy(NativeHandle::Operation(operation));
            live::retire();
        }
        for slot in &mut self.descriptors {
            let descriptor = std::mem::replace(slot, std::ptr::null_mut());
            if !descriptor.is_null() {
                destroy(NativeHandle::Descriptor(descriptor));
                live::retire();
            }
        }
    }

    /// Destroy every non-null handle inside `runtime`'s CUDA context using `vtable`.
    ///
    /// # Safety
    ///
    /// Every non-null handle must belong to `runtime`'s CUDA context and have no queued GPU work
    /// still reading it.
    unsafe fn destroy_on_runtime(&mut self, runtime: &CudaRuntime, vtable: &Vtable) {
        if self.is_empty() {
            return;
        }
        drop(runtime.with_raw_locked(Vec::new(), |_raw| {
            self.destroy_with(|handle| match handle {
                NativeHandle::Plan(plan) => {
                    let _ = (vtable.destroy_plan)(plan);
                }
                NativeHandle::Preference(preference) => {
                    let _ = (vtable.destroy_plan_preference)(preference);
                }
                NativeHandle::Operation(operation) => {
                    let _ = (vtable.destroy_operation_descriptor)(operation);
                }
                NativeHandle::Descriptor(descriptor) => {
                    let _ = (vtable.destroy_tensor_descriptor)(descriptor);
                }
            });
        }));
    }
}

/// A cached plan and the workspace it was planned with.
struct CachedPlan {
    handles: PlanHandles,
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
/// Every handle is recorded as soon as the library returns it, so a refusal at any later
/// stage — the next descriptor, the operation, the preference, the workspace estimate, the plan
/// itself, or a plan cache that cannot evict — destroys exactly the handles that already
/// exist. Calling [`PlanBuild::into_cached`] disarms the guard and hands them to the plan cache
/// instead.
#[must_use = "bind the plan build guard and commit it with `into_cached`; dropping it destroys acquired native handles"]
struct PlanBuild<F: FnOnce(&mut PlanHandles)> {
    handles: PlanHandles,
    teardown: Option<F>,
}

impl<F: FnOnce(&mut PlanHandles)> PlanBuild<F> {
    fn with_teardown(teardown: F) -> PlanBuild<F> {
        PlanBuild {
            handles: PlanHandles::empty(),
            teardown: Some(teardown),
        }
    }

    /// Record a descriptor the library just created.
    fn set_descriptor(&mut self, index: usize, handle: ct::cutensorTensorDescriptor_t) {
        self.handles.set_descriptor(index, handle);
    }

    /// Record the operation descriptor the library just created.
    fn set_operation(&mut self, handle: ct::cutensorOperationDescriptor_t) {
        self.handles.set_operation(handle);
    }

    /// Record the plan preference the library just created.
    fn set_preference(&mut self, handle: ct::cutensorPlanPreference_t) {
        self.handles.set_preference(handle);
    }

    /// Record the plan the library just created.
    fn set_plan(&mut self, handle: ct::cutensorPlan_t) {
        self.handles.set_plan(handle);
    }

    /// Record a successful creation before the enclosing raw scope can fail to seal.
    fn record_plan_creation(
        &mut self,
        status: ct::cutensorStatus_t,
        plan: ct::cutensorPlan_t,
        op: &'static str,
    ) -> Result<(), GpuError> {
        check(status, op, "cutensorCreatePlan")?;
        self.set_plan(plan);
        Ok(())
    }

    /// Hand the handles to the plan cache, so dropping the guard does not destroy them.
    fn into_cached(mut self, workspace_bytes: u64) -> CachedPlan {
        self.teardown = None;
        CachedPlan {
            handles: std::mem::replace(&mut self.handles, PlanHandles::empty()),
            workspace_bytes,
        }
    }
}

impl<F: FnOnce(&mut PlanHandles)> Drop for PlanBuild<F> {
    fn drop(&mut self) {
        if let Some(teardown) = self.teardown.take() {
            teardown(&mut self.handles);
        }
    }
}

/// Create a [`PlanBuild`] whose drop path destroys every acquired handle inside `runtime`'s CUDA
/// context using `vtable`.
fn plan_build(runtime: &CudaRuntime, vtable: &Vtable) -> PlanBuild<impl FnOnce(&mut PlanHandles)> {
    let runtime = runtime.clone();
    let vtable = *vtable;
    PlanBuild::with_teardown(move |handles| {
        // SAFETY: the raw scope activates the context these handles belong to, and a handle is
        // only ever recorded after the library returned it; nothing has run against an
        // uncommitted plan, so destroying it without draining the stream is the order a refused
        // build leaves.
        unsafe {
            handles.destroy_on_runtime(&runtime, &vtable);
        }
    })
}

/// Thread-local counters that make a leaked plan handle visible to a test.
///
/// Counters are thread-local rather than process-wide so concurrent tests in the same `cargo test`
/// process do not pollute each other's `(created, retired)` deltas (#3457). Outside tests both
/// hooks compile to no-ops.
mod live {
    #[cfg(test)]
    use std::cell::Cell;

    #[cfg(test)]
    thread_local! {
        static CREATED: Cell<u64> = const { Cell::new(0) };
        static RETIRED: Cell<u64> = const { Cell::new(0) };
    }

    /// One handle the library created.
    pub(super) fn record() {
        #[cfg(test)]
        CREATED.with(|count| count.set(count.get() + 1));
    }

    /// One handle that was destroyed.
    pub(super) fn retire() {
        #[cfg(test)]
        RETIRED.with(|count| count.set(count.get() + 1));
    }

    /// Handles created so far on this thread.
    #[cfg(test)]
    pub(super) fn created() -> u64 {
        CREATED.with(Cell::get)
    }

    /// Handles destroyed so far on this thread.
    #[cfg(test)]
    pub(super) fn retired() -> u64 {
        RETIRED.with(Cell::get)
    }
}

/// Handles created and destroyed so far on this thread, for leak tests.
#[cfg(test)]
pub(crate) fn plan_handles() -> (u64, u64) {
    (live::created(), live::retired())
}

/// Make the next plan build on this thread fail right after `stage` handles exist
/// (**crate-private**).
///
/// The only reachable failure mode a test can arrange without a broken driver is a refused
/// `cutensorCreateTensorDescriptor`; every later stage needs the vendor to refuse a request it
/// accepts, so it is injected here instead. The arm is thread-local and disarms itself once used.
#[cfg(test)]
pub(crate) fn arm_plan_build_failure(stage: u64) {
    FAIL_AT.with(|armed| armed.set(stage));
}

#[cfg(test)]
thread_local! {
    static FAIL_AT: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static NO_RECOMMENDATION: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Make the next contraction plan build on this thread treat its `CUTENSOR_WORKSPACE_DEFAULT`
/// estimate as refused (**crate-private**), so the no-recommendation fallback can be exercised on
/// a device whose library always answers. The arm is thread-local and disarms itself once used.
#[cfg(test)]
pub(crate) fn arm_no_recommendation() {
    NO_RECOMMENDATION.with(|armed| armed.set(true));
}

/// Whether a test armed [`arm_no_recommendation`] on this thread; always `false` outside tests.
fn take_no_recommendation() -> bool {
    #[cfg(test)]
    return NO_RECOMMENDATION.with(|armed| armed.replace(false));
    #[cfg(not(test))]
    false
}

pub(crate) fn map_pool_alloc_error(error: t4a_cuda_runtime::Error) -> GpuError {
    match &error {
        t4a_cuda_runtime::Error::OutOfMemory { bytes } => GpuError::OutOfMemory {
            bytes: *bytes,
            detail: error.to_string(),
        },
        _ => GpuError::Unavailable {
            detail: error.to_string(),
        },
    }
}

/// The runtime as the source of a contraction's per-call workspace.
///
/// With `TENFERRO_CUDA_ALLOCATOR=pool`, workspaces come from the runtime's `CUmemoryPool`;
/// by default (`vmm`, #3030), the runtime is opened with
/// `t4a_cuda_runtime::CachingAllocator`, so tensor storage and contraction workspaces share one
/// coalescing allocator with no separate workspace cache.
struct RuntimePool<'a>(&'a CudaRuntime);

impl workspace::WorkspacePool for RuntimePool<'_> {
    type Buffer = DeviceBuffer;
    type Error = GpuError;

    fn take(&mut self, bytes: u64) -> Result<DeviceBuffer, GpuError> {
        let bytes = usize::try_from(bytes).map_err(|_| GpuError::Unavailable {
            detail: format!("a {bytes}-byte cuTENSOR workspace does not fit the address space"),
        })?;
        // Zeroed, not uninitialised, under both the default `vmm` and `TENFERRO_CUDA_ALLOCATOR=pool`:
        // `t4a-cuda-runtime`'s raw scope registers only initialised `Buffer`s (`UninitBuffer` has no
        // raw-scope registration, and `assume_init` would claim every byte written, which a
        // library's scratch never is). Under `vmm` this therefore enqueues `cuMemsetD8Async` per
        // contraction, matching the `pool` path.
        let mut guard = self.0.submit();
        guard.alloc_zeroed(bytes, 256).map_err(map_pool_alloc_error)
    }

    fn len(buffer: &DeviceBuffer) -> u64 {
        buffer.len() as u64
    }

    fn too_small(needed: u64, got: u64) -> GpuError {
        GpuError::Unavailable {
            detail: format!(
                "the pool gave a {got}-byte cuTENSOR workspace to a plan created with {needed}"
            ),
        }
    }
}

/// Fail this plan build if a test armed it for this stage on this thread; a no-op outside tests.
#[allow(unused_variables)]
fn plan_build_failure(op: &'static str, stage: u64) -> Result<(), GpuError> {
    #[cfg(test)]
    if FAIL_AT.with(|armed| {
        if armed.get() == stage {
            armed.set(0);
            true
        } else {
            false
        }
    }) {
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
        self.with_contraction_traces(
            |error| error,
            |this| {
                let descriptor = request.descriptor();
                let prepared =
                    this.prepare_contraction(&descriptor, 0, request.alpha, request.beta)?;
                let handle = this.handle;
                let vtable = &this.vtable;
                let runtime = &this.runtime;
                let (a, b, c, d) = (
                    request.a.buffer,
                    request.b.buffer,
                    request.c.map(|operand| operand.buffer),
                    request.d.buffer,
                );
                // The workspace is borrowed from the active allocator for this one call and dropped
                // when the call has been enqueued: under the default `vmm` it returns the block to
                // `CachingAllocator`'s per-stream cache in stream order with no driver free; under
                // `TENFERRO_CUDA_ALLOCATOR=pool` it enqueues `cuMemFreeAsync` on the same stream
                // (#2998, #3030). The handle keeps no workspace between calls.
                workspace::run_with_workspace(
                    &mut RuntimePool(runtime),
                    prepared.workspace_bytes,
                    |workspace| {
                        launch_contraction(
                            runtime, vtable, handle, &prepared, a, b, c, d, workspace,
                        )
                    },
                )
            },
        )
    }

    /// Execute one allocating contraction, ordering workspace borrow and `alloc_output`
    /// largest-first (#2998, #3030).
    ///
    /// When `workspace_bytes > output_bytes` (e.g. `8 GiB + 32 KiB` workspace next to an `8 GiB`
    /// output), borrowing the workspace first avoids front-splitting a bounded hole just shy of
    /// the workspace. When `workspace_bytes <= output_bytes` (e.g. `32 MiB` workspace next to an
    /// `8 GiB` output), allocating the destination first prevents the small transient workspace
    /// from landing at the head of a large free gap and shifting the long-lived output off offset
    /// zero. The borrowed workspace is released on every exit path (success or error), while the
    /// allocated destination buffer is returned on success.
    ///
    /// # Panics
    ///
    /// Only if the plan cache and the workspace it just stored disagree, which is an internal
    /// invariant: the plan is inserted before it is read back.
    ///
    /// # Errors
    ///
    /// `map_gpu_error` for invalid operand descriptors, plan creation, workspace borrowing, or
    /// `cutensorContract` failures, and `alloc_output`'s own error if allocating the destination
    /// fails.
    pub(crate) fn contract_allocating<E>(
        &mut self,
        request: &AllocatingContraction<'_>,
        alloc_output: impl FnOnce(&CudaRuntime) -> Result<DeviceBuffer, E>,
        map_gpu_error: impl Fn(GpuError) -> E,
    ) -> Result<DeviceBuffer, E> {
        self.with_contraction_traces(&map_gpu_error, |this| {
            let descriptor = request.descriptor();
            let prepared = this
                .prepare_contraction(
                    &descriptor,
                    request.output_bytes,
                    request.alpha,
                    request.beta,
                )
                .map_err(&map_gpu_error)?;
            let handle = this.handle;
            let vtable = &this.vtable;
            let runtime = &this.runtime;
            let (a, b) = (request.a.buffer, request.b.buffer);
            let c_is_d = request.c_is_d;
            workspace::run_with_workspace_and_output(
                &mut RuntimePool(runtime),
                prepared.workspace_bytes,
                request.output_bytes,
                || alloc_output(runtime),
                |workspace, output| {
                    launch_contraction(
                        runtime,
                        vtable,
                        handle,
                        &prepared,
                        a,
                        b,
                        c_is_d.then_some(output),
                        output,
                        workspace,
                    )
                },
                &map_gpu_error,
            )
        })
    }

    /// Wrap one contraction body with the `TENFERRO_CUDA_POOL_TRACE` and
    /// `TENFERRO_CUDA_LIVE_TRACE` samplers when enabled.
    fn with_contraction_traces<R, E>(
        &mut self,
        map_gpu_error: impl Fn(GpuError) -> E,
        run: impl FnOnce(&mut Self) -> Result<R, E>,
    ) -> Result<R, E> {
        // The one steady-path branch of the `TENFERRO_CUDA_POOL_TRACE` trace (#2998).
        if self.pool_trace.is_none() {
            return self.with_live_trace(map_gpu_error, run);
        }
        let before = super::pool_trace::counters(&self.runtime).map_err(|error| {
            map_gpu_error(GpuError::Unavailable {
                detail: error.to_string(),
            })
        })?;
        let result = self.with_live_trace(&map_gpu_error, run);
        if result.is_ok() {
            let after = super::pool_trace::counters(&self.runtime).map_err(|error| {
                map_gpu_error(GpuError::Unavailable {
                    detail: error.to_string(),
                })
            })?;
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

    /// Wrap one contraction body with the `TENFERRO_CUDA_LIVE_TRACE` sampler when enabled.
    fn with_live_trace<R, E>(
        &mut self,
        map_gpu_error: impl Fn(GpuError) -> E,
        run: impl FnOnce(&mut Self) -> Result<R, E>,
    ) -> Result<R, E> {
        // The one steady-path branch of the `TENFERRO_CUDA_LIVE_TRACE` trace (#2998).
        if self.trace.is_none() {
            return run(self);
        }
        let before = self
            .runtime
            .stats()
            .map_err(|error| {
                map_gpu_error(GpuError::Unavailable {
                    detail: error.to_string(),
                })
            })?
            .live_bytes as u64;
        let result = run(self);
        if result.is_ok() {
            let after = self
                .runtime
                .stats()
                .map_err(|error| {
                    map_gpu_error(GpuError::Unavailable {
                        detail: error.to_string(),
                    })
                })?
                .live_bytes as u64;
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

    /// Validate operand descriptors, look up or build the cached plan, and encode coefficients.
    fn prepare_contraction(
        &mut self,
        descriptor: &ContractionDescriptor<'_>,
        pending_output_bytes: u64,
        alpha: (f64, f64),
        beta: (f64, f64),
    ) -> Result<PreparedContraction, GpuError> {
        validate_contraction_operands(descriptor)?;
        let signature = signature_of(descriptor);
        if self.plans.contains_key(&signature) {
            self.warm_hits += 1;
        } else {
            let plan = self.build_plan(descriptor, pending_output_bytes)?;
            self.insert_plan(signature.clone(), plan)?;
        }
        let cached = self.plans.get(&signature).expect("plan inserted above");
        let plan = cached.handles.plan;
        let workspace_bytes = cached.workspace_bytes;
        self.workspace_bytes = workspace_bytes;
        if descriptor.c.is_none() && beta != (0.0, 0.0) {
            return Err(GpuError::unsupported(
                "contract",
                "a non-zero beta needs an addend operand",
            ));
        }
        let alpha = Contraction::coefficient(descriptor.dtype, alpha)?;
        let beta = Contraction::coefficient(descriptor.dtype, beta)?;
        Ok(PreparedContraction {
            plan,
            workspace_bytes,
            alpha,
            beta,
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
        let plan = cached.handles.plan;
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
            drop(self.runtime.with_raw_locked(Vec::new(), |_raw| {
                let _ = cudarc::driver::sys::cuEventDestroy_v2(event);
            }));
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
        let mut build = plan_build(&self.runtime, vtable);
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
                                build.handles.descriptors[0],
                                request.input.modes.as_ptr(),
                                ct::cutensorOperator_t::CUTENSOR_OP_IDENTITY,
                                build.handles.descriptors[1],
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
                        plan_build_failure("permute", 4)?;
                        let mut workspace_bytes = 0u64;
                        check(
                            (vtable.estimate_workspace_size)(
                                handle,
                                build.handles.operation,
                                build.handles.preference,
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
            unsafe {
                self.runtime
                    .with_raw_locked(Vec::new(), |_raw| {
                        let status = (vtable.create_plan)(
                            handle,
                            &mut plan,
                            build.handles.operation,
                            build.handles.preference,
                            workspace_bytes,
                        );
                        build.record_plan_creation(status, plan, "permute")
                    })
                    .map_err(|error| GpuError::Unavailable {
                        detail: error.to_string(),
                    })?
            }?;
        }
        plan_build_failure("permute", 5)?;
        Ok(build.into_cached(workspace_bytes))
    }

    fn build_plan(
        &mut self,
        descriptor: &ContractionDescriptor<'_>,
        pending_output_bytes: u64,
    ) -> Result<CachedPlan, GpuError> {
        let handle = self.handle;
        let dtype = descriptor.dtype;
        // cuTENSOR rejects CONJ for real scalars, whose conjugation is the identity.
        let is_complex = matches!(dtype, DType::C32 | DType::C64);
        let data_type = data_type_of(dtype)?;
        let compute = self.compute_descriptor(dtype)?;
        let vtable = &self.vtable;
        let operands: [Option<OperandLayout<'_>>; 4] = [
            Some(descriptor.a),
            Some(descriptor.b),
            descriptor.c,
            Some(descriptor.d),
        ];
        let mut build = plan_build(&self.runtime, vtable);
        // The memory the runtime allocator and the device can supply now, read before the raw
        // scope takes the submission lock (`runtime.stats()` needs it too). Under both the
        // default `vmm` (`CachingAllocator`) and `TENFERRO_CUDA_ALLOCATOR=pool` (`CUmemoryPool`),
        // `pool_trace::counters` reads `(used, reserved)` from the single active allocator. For
        // an allocating contraction whose destination will be allocated right after the workspace,
        // `pending_output_bytes` reserves that output's budget so the workspace limit still leaves
        // room for it (#2998, #3030).
        let counters =
            super::pool_trace::counters(&self.runtime).map_err(|error| GpuError::Unavailable {
                detail: error.to_string(),
            })?;
        let available = workspace::available_bytes_after_reserve(&counters, pending_output_bytes);
        let limit = {
            // SAFETY: descriptors and the operation descriptor are created from the
            // caller's signature and destroyed with the cached plan; the raw scope
            // activates the context the handle belongs to without touching any device buffer.
            unsafe {
                self.runtime
                    .with_raw_locked(Vec::new(), |_raw| {
                        for (index, operand) in operands.iter().enumerate() {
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
                        let [desc_a, desc_b, desc_c, desc_d] = build.handles.descriptors;
                        let mode = |operand: &OperandLayout<'_>| operand.modes.as_ptr();
                        // A contraction without an addend passes the destination as C: both
                        // cuTENSOR and the BLAS family guarantee that a zero `beta` never reads
                        // C, and this version rejects a null C descriptor outright.
                        let (c_modes, c_desc) = match descriptor.c {
                            Some(c) => (mode(&c), desc_c),
                            None => (mode(&descriptor.d), desc_d),
                        };
                        let mut operation = std::ptr::null_mut();
                        check(
                            (vtable.create_contraction)(
                                handle,
                                &mut operation,
                                desc_a,
                                mode(&descriptor.a),
                                if descriptor.conj_a && is_complex {
                                    ct::cutensorOperator_t::CUTENSOR_OP_CONJ
                                } else {
                                    ct::cutensorOperator_t::CUTENSOR_OP_IDENTITY
                                },
                                desc_b,
                                mode(&descriptor.b),
                                if descriptor.conj_b && is_complex {
                                    ct::cutensorOperator_t::CUTENSOR_OP_CONJ
                                } else {
                                    ct::cutensorOperator_t::CUTENSOR_OP_IDENTITY
                                },
                                c_desc,
                                c_modes,
                                ct::cutensorOperator_t::CUTENSOR_OP_IDENTITY,
                                desc_d,
                                mode(&descriptor.d),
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
                            build.handles.operation,
                            build.handles.preference,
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
                                        build.handles.operation,
                                        build.handles.preference,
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
            unsafe {
                self.runtime
                    .with_raw_locked(Vec::new(), |_raw| {
                        let status = (vtable.create_plan)(
                            handle,
                            &mut plan,
                            build.handles.operation,
                            build.handles.preference,
                            limit_bytes,
                        );
                        build.record_plan_creation(status, plan, "contract")
                    })
                    .map_err(|error| GpuError::Unavailable {
                        detail: error.to_string(),
                    })?
            }?;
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
    fn destroy_plan(&self, mut cached: CachedPlan) {
        // SAFETY: the raw scope activates the context the plan belongs to, and the caller proved
        // nothing still reads it.
        unsafe {
            cached
                .handles
                .destroy_on_runtime(&self.runtime, &self.vtable);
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
            drop(self.runtime.with_raw_locked(Vec::new(), |_raw| {
                let _ = (self.vtable.destroy)(handle);
            }));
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

/// Validate every operand's mode, extent and stride list lengths against cuTENSOR's rank bound.
pub(crate) fn validate_contraction_operands(
    descriptor: &ContractionDescriptor<'_>,
) -> Result<(), GpuError> {
    for operand in [descriptor.a, descriptor.b, descriptor.d]
        .into_iter()
        .chain(descriptor.c)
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
    Ok(())
}

#[cfg(feature = "test-hooks")]
thread_local! {
    /// One-shot test hook: make the next contraction submission report a failure after its
    /// `cutensorContract` call has been enqueued.
    static FAIL_NEXT_CONTRACTION_SEAL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Test hook (feature `test-hooks`): make the next contraction submission return an error
/// after its `cutensorContract` call has been enqueued.
///
/// This models the raw-scope seal failing after the vendor call was enqueued, the failure mode
/// `pinv_into` stages its closing contraction for (#3401). The arm is one-shot and thread-local.
///
/// # Examples
///
/// ```
/// tenferro_gpu::cuda::fail_next_contraction_seal_after_enqueue();
/// ```
#[cfg(feature = "test-hooks")]
pub fn fail_next_contraction_seal_after_enqueue() {
    FAIL_NEXT_CONTRACTION_SEAL.with(|armed| armed.set(true));
}

#[cfg(feature = "test-hooks")]
fn take_contraction_seal_failure() -> bool {
    FAIL_NEXT_CONTRACTION_SEAL.with(|armed| armed.replace(false))
}

/// Register every operand and any borrowed workspace in a raw scope and enqueue `cutensorContract`.
#[allow(clippy::too_many_arguments)]
fn launch_contraction(
    runtime: &CudaRuntime,
    vtable: &Vtable,
    handle: ct::cutensorHandle_t,
    prepared: &PreparedContraction,
    a: &DeviceBuffer,
    b: &DeviceBuffer,
    c: Option<&DeviceBuffer>,
    d: &DeviceBuffer,
    workspace: Option<&DeviceBuffer>,
) -> Result<(), GpuError> {
    let mut resources = vec![
        RawResource::Buffer(a),
        RawResource::Buffer(b),
        RawResource::Buffer(d),
    ];
    if let Some(workspace) = workspace {
        resources.push(RawResource::Buffer(workspace));
    }
    if let Some(c) = c {
        resources.push(RawResource::Buffer(c));
    }
    // SAFETY: the raw scope registered every operand and any workspace buffer in this
    // runtime, so the addresses belong to it and stay alive until the scope's
    // completion; the workspace holds at least the plan's limit
    // (`run_with_workspace` checked it), or is null for a zero limit, which cuTENSOR
    // accepts; the coefficients are live stack values in host pointer mode.
    let submitted = unsafe {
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
                    Some(workspace) => address(workspace)?,
                    None => std::ptr::null_mut(),
                };
                let stream = raw.stream() as usize as ct::cudaStream_t;
                (vtable.contract)(
                    handle,
                    prepared.plan,
                    prepared.alpha.as_ptr(),
                    a,
                    b,
                    prepared.beta.as_ptr(),
                    c_ptr,
                    d,
                    workspace_ptr,
                    prepared.workspace_bytes,
                    stream,
                )
                .pipe(check_vendor("contract", "cutensorContract"))
            })
            .map_err(|error| GpuError::Unavailable {
                detail: error.to_string(),
            })?
    };
    #[cfg(feature = "test-hooks")]
    if submitted.is_ok() && take_contraction_seal_failure() {
        return Err(GpuError::Unavailable {
            detail: "injected contraction seal failure after enqueue".to_owned(),
        });
    }
    submitted
}

/// The plan cache key: dtype, then every operand's modes, extents and strides.
pub(crate) fn signature_of(descriptor: &ContractionDescriptor<'_>) -> Vec<i64> {
    let mut key = Vec::with_capacity(64);
    key.push(dtype_tag(descriptor.dtype));
    key.push(i64::from(descriptor.conj_a));
    key.push(i64::from(descriptor.conj_b));
    for operand in [
        Some(descriptor.a),
        Some(descriptor.b),
        descriptor.c,
        Some(descriptor.d),
    ] {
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
