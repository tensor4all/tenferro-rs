//! Pre-validated CPU light kernels for `Runtime::run_direct` (tenferro-rs#2874 stage 3).
//!
//! Lowering runs once per `(Prepared, CpuEngine)` inside
//! [`CpuEngine::prepare_light_kernel`](tenferro_runtime::ExecutionEngine::prepare_light_kernel):
//! - resolves `require_cpu_capability` and dtype dispatch once;
//! - validates output injectivity once (`ValidatedDestinationLayout` / `CopyPlan`);
//! - precomputes input spans, contiguity flags, fused traversal plans, and
//!   structural copy plans once;
//! - captures the engine's thread budget.
//!
//! At run time (inside `CpuEngine::run_light_scope`, which checks `broken` and
//! installs the unwind guard once per program run), each light kernel checks the
//! thread budget and O(1) input buffer spans, checks out a prevalidated pooled
//! output buffer, and runs the monomorphized kernel with zero capability scans
//! and zero per-call `is_injective_layout` passes.

use std::alloc::Layout;
use std::any::Any;
use std::cell::Cell;
use std::mem::MaybeUninit;
use std::sync::Arc;

use num_complex::{Complex32, Complex64};
use strided_basic::execution::{
    build_plan_fused, build_plan_fused_small, compute_costs, for_each_inner_block_preordered,
    is_injective_layout, map_into_validated, mapreduce_threaded, parallel_width,
    validate_destination_layout, zip_map2_into_validated, KernelClass, KernelPlan, SendPtr,
    ValidatedDestinationLayout, SMALL_TENSOR_THRESHOLD,
};
use strided_basic::{
    CopyPlan, InlineVec, OperandVec, RawStridedMut, RawStridedRef, StridedView, StridedViewMut,
};
use tenferro_core_ops::PrimitiveOpKind;
use tenferro_runtime::{
    LightInputSpec, LightKernel, LightKernelFn, LightKernelLayout, LightKernelRequest,
};
use tenferro_tensor::{
    validate::checked_shape_product, CapabilityAxis, DType, Placement, ShapeVec, StrideVec, Tensor,
    TensorRead, TensorScalar, TensorView, TypedTensorView,
};
use threadteam::Exec;
use tinyvec::TinyVec;

use crate::analytic::{
    require_cpu_capability, IntegerPowElem, PowElem, RealAnalyticElem, UnaryAnalyticElem,
};
use crate::buffer_pool::PoolScalar;
use crate::simd_math::{self, VectorKernel};
use crate::{CpuEngine, PooledUninitOutput};

const OP: &str = "CpuLightKernel";

thread_local! {
    static CPU_CAPABILITY_LOOKUPS: Cell<u64> = const { Cell::new(0) };
}

pub(crate) fn count_capability_lookup() {
    CPU_CAPABILITY_LOOKUPS.with(|count| count.set(count.get() + 1));
}

pub(crate) fn capability_lookup_count() -> u64 {
    CPU_CAPABILITY_LOOKUPS.with(Cell::get)
}

/// Per-scalar view extraction helper so monomorphized light kernels read a
/// `TensorRead` with a single discriminant check and no dtype match table.
trait LightReadScalar: Copy + PoolScalar + TensorScalar + Send + Sync + 'static {
    fn extract_view<'a>(view: &'a TensorView<'a>) -> Option<&'a TypedTensorView<'a, Self>>;
}

#[cfg(feature = "dtype-f32")]
impl LightReadScalar for f32 {
    #[inline]
    fn extract_view<'a>(view: &'a TensorView<'a>) -> Option<&'a TypedTensorView<'a, Self>> {
        match view {
            TensorView::F32(v) => Some(v),
            _ => None,
        }
    }
}

#[cfg(feature = "dtype-f64")]
impl LightReadScalar for f64 {
    #[inline]
    fn extract_view<'a>(view: &'a TensorView<'a>) -> Option<&'a TypedTensorView<'a, Self>> {
        match view {
            TensorView::F64(v) => Some(v),
            _ => None,
        }
    }
}

#[cfg(feature = "dtype-i32")]
impl LightReadScalar for i32 {
    #[inline]
    fn extract_view<'a>(view: &'a TensorView<'a>) -> Option<&'a TypedTensorView<'a, Self>> {
        match view {
            TensorView::I32(v) => Some(v),
            _ => None,
        }
    }
}

#[cfg(feature = "dtype-i64")]
impl LightReadScalar for i64 {
    #[inline]
    fn extract_view<'a>(view: &'a TensorView<'a>) -> Option<&'a TypedTensorView<'a, Self>> {
        match view {
            TensorView::I64(v) => Some(v),
            _ => None,
        }
    }
}

#[cfg(feature = "dtype-bool")]
impl LightReadScalar for bool {
    #[inline]
    fn extract_view<'a>(view: &'a TensorView<'a>) -> Option<&'a TypedTensorView<'a, Self>> {
        match view {
            TensorView::Bool(v) => Some(v),
            _ => None,
        }
    }
}

#[cfg(feature = "dtype-c32")]
impl LightReadScalar for Complex32 {
    #[inline]
    fn extract_view<'a>(view: &'a TensorView<'a>) -> Option<&'a TypedTensorView<'a, Self>> {
        match view {
            TensorView::C32(v) => Some(v),
            _ => None,
        }
    }
}

#[cfg(feature = "dtype-c64")]
impl LightReadScalar for Complex64 {
    #[inline]
    fn extract_view<'a>(view: &'a TensorView<'a>) -> Option<&'a TypedTensorView<'a, Self>> {
        match view {
            TensorView::C64(v) => Some(v),
            _ => None,
        }
    }
}

fn tinyvec_heap_bytes<A: tinyvec::Array>(vec: &TinyVec<A>) -> usize {
    if vec.is_heap() {
        vec.len().saturating_mul(std::mem::size_of::<A::Item>())
    } else {
        0
    }
}

/// Prevalidated plan for unary analytic kernels (with SIMD vector path).
struct UnaryAnalyticPlan {
    validated: ValidatedDestinationLayout,
    contiguous: bool,
    fused_dims: InlineVec<usize>,
    ordered_strides: OperandVec<InlineVec<isize>>,
    block: InlineVec<usize>,
    costs: InlineVec<isize>,
    vector: VectorKernel,
    op_kind: PrimitiveOpKind,
    dtype: DType,
}

impl UnaryAnalyticPlan {
    fn heap_bytes(&self) -> usize {
        let mut total = tinyvec_heap_bytes(&self.fused_dims)
            .saturating_add(tinyvec_heap_bytes(&self.ordered_strides))
            .saturating_add(tinyvec_heap_bytes(&self.block))
            .saturating_add(tinyvec_heap_bytes(&self.costs));
        for strides in &self.ordered_strides {
            total = total.saturating_add(tinyvec_heap_bytes(strides));
        }
        total
    }
}

/// Prevalidated plan for unary/binary basic elementwise and broadcast kernels.
struct ElementwisePlan {
    validated: ValidatedDestinationLayout,
    contiguous: bool,
    op_kind: PrimitiveOpKind,
    dtype: DType,
    /// Whether the second operand of a binary op was originally rank-0 (scalar
    /// broadcast), even if its composed layout was expanded to the output shape.
    rhs_is_scalar: bool,
    /// Present for `BroadcastInDim`: input strides mapped into the output shape
    /// (with 0-strides on broadcast axes).
    broadcast_strides: Option<StrideVec>,
}

impl ElementwisePlan {
    fn heap_bytes(&self) -> usize {
        self.broadcast_strides
            .as_ref()
            .map_or(0, tinyvec_heap_bytes)
    }
}

/// Prevalidated plan for materializing `Transpose` and `Reshape`.
struct StructuralCopyPlan {
    plan: CopyPlan,
    /// Shape used for the copy destination/source (`output.dims` for transpose,
    /// `input.dims` for reshape).
    copy_dims: ShapeVec,
    copy_dst_strides: StrideVec,
    copy_src_strides: StrideVec,
}

impl StructuralCopyPlan {
    fn heap_bytes(&self) -> usize {
        tinyvec_heap_bytes(&self.copy_dims)
            .saturating_add(tinyvec_heap_bytes(&self.copy_dst_strides))
            .saturating_add(tinyvec_heap_bytes(&self.copy_src_strides))
    }
}

/// Entry point wired from `ExecutionEngine::prepare_light_kernel` on `CpuEngine`.
pub(crate) fn prepare_cpu_light_kernel(
    engine: &CpuEngine,
    request: &LightKernelRequest<'_>,
) -> Option<LightKernel> {
    let thread_budget = engine.thread_budget().get();
    match request.op {
        PrimitiveOpKind::Exp
        | PrimitiveOpKind::Log
        | PrimitiveOpKind::Sin
        | PrimitiveOpKind::Cos
        | PrimitiveOpKind::Tanh
        | PrimitiveOpKind::Sqrt
        | PrimitiveOpKind::Rsqrt
        | PrimitiveOpKind::Expm1
        | PrimitiveOpKind::Log1p
        | PrimitiveOpKind::Erf
        | PrimitiveOpKind::Erfc => prepare_unary_analytic(request, thread_budget),
        PrimitiveOpKind::Neg
        | PrimitiveOpKind::Conj
        | PrimitiveOpKind::Abs
        | PrimitiveOpKind::Sign => prepare_unary_basic(request, thread_budget),
        PrimitiveOpKind::Add
        | PrimitiveOpKind::Sub
        | PrimitiveOpKind::Mul
        | PrimitiveOpKind::Div
        | PrimitiveOpKind::Rem
        | PrimitiveOpKind::Maximum
        | PrimitiveOpKind::Minimum
        | PrimitiveOpKind::Pow
        | PrimitiveOpKind::Xlogy => prepare_binary(request, thread_budget),
        PrimitiveOpKind::Transpose => prepare_transpose(request, thread_budget),
        PrimitiveOpKind::Reshape => prepare_reshape(request, thread_budget),
        PrimitiveOpKind::BroadcastInDim => prepare_broadcast(request, thread_budget),
        _ => None,
    }
}

fn dtype_elem_size(dtype: DType) -> Option<usize> {
    match dtype {
        #[cfg(feature = "dtype-f32")]
        DType::F32 => Some(std::mem::size_of::<f32>()),
        #[cfg(feature = "dtype-f64")]
        DType::F64 => Some(std::mem::size_of::<f64>()),
        #[cfg(feature = "dtype-i32")]
        DType::I32 => Some(std::mem::size_of::<i32>()),
        #[cfg(feature = "dtype-i64")]
        DType::I64 => Some(std::mem::size_of::<i64>()),
        #[cfg(feature = "dtype-bool")]
        DType::Bool => Some(std::mem::size_of::<bool>()),
        #[cfg(feature = "dtype-c32")]
        DType::C32 => Some(std::mem::size_of::<Complex32>()),
        #[cfg(feature = "dtype-c64")]
        DType::C64 => Some(std::mem::size_of::<Complex64>()),
        _ => None,
    }
}

fn output_byte_len(dtype: DType, len: usize) -> Option<usize> {
    match dtype {
        #[cfg(feature = "dtype-f32")]
        DType::F32 => Layout::array::<f32>(len).ok().map(|l| l.size()),
        #[cfg(feature = "dtype-f64")]
        DType::F64 => Layout::array::<f64>(len).ok().map(|l| l.size()),
        #[cfg(feature = "dtype-i32")]
        DType::I32 => Layout::array::<i32>(len).ok().map(|l| l.size()),
        #[cfg(feature = "dtype-i64")]
        DType::I64 => Layout::array::<i64>(len).ok().map(|l| l.size()),
        #[cfg(feature = "dtype-bool")]
        DType::Bool => Layout::array::<bool>(len).ok().map(|l| l.size()),
        #[cfg(feature = "dtype-c32")]
        DType::C32 => Layout::array::<Complex32>(len).ok().map(|l| l.size()),
        #[cfg(feature = "dtype-c64")]
        DType::C64 => Layout::array::<Complex64>(len).ok().map(|l| l.size()),
        _ => None,
    }
}

fn validate_output_layout(
    output: &LightKernelLayout,
    output_dtype: DType,
) -> Option<(usize, usize, ValidatedDestinationLayout)> {
    let len = checked_shape_product(OP, "output", &output.dims).ok()?;
    let byte_len = output_byte_len(output_dtype, len)?;
    tenferro_cpu_basic::count_injectivity_validation();
    let validated = validate_destination_layout(&output.dims, &output.strides).ok()?;
    Some((len, byte_len, validated))
}

fn build_input_spec(layout: &LightKernelLayout) -> Option<LightInputSpec> {
    let span = layout.relative_span()?;
    Some(LightInputSpec {
        dims: layout.dims.clone(),
        strides: layout.strides.clone(),
        offset_delta: layout.offset_delta,
        span,
    })
}

fn is_unit_contiguous_same_order(
    dims: &[usize],
    dst_strides: &[isize],
    src_strides: &[isize],
) -> bool {
    if dims.len() != dst_strides.len() || dims.len() != src_strides.len() {
        return false;
    }
    if dims.contains(&0) {
        return true;
    }
    let mut expected = 1isize;
    for ((&dim, &ds), &ss) in dims.iter().zip(dst_strides).zip(src_strides) {
        if dim > 1 {
            if ds != expected || ss != expected {
                return false;
            }
            let Some(next) = isize::try_from(dim)
                .ok()
                .and_then(|d| expected.checked_mul(d))
            else {
                return false;
            };
            expected = next;
        }
    }
    true
}

// ============================================================================
// Runtime helpers shared across light kernels
// ============================================================================

#[inline]
fn downcast_cpu_engine(engine: &mut dyn Any) -> Option<&mut CpuEngine> {
    engine.downcast_mut::<CpuEngine>()
}

#[inline]
fn read_host_slice_and_offset<'a, T: LightReadScalar>(
    read: &'a TensorRead<'a>,
) -> crate::Result<(&'a [T], isize)> {
    match read {
        TensorRead::Tensor(tensor) => {
            let typed = tensor.as_typed::<T>().ok_or_else(|| {
                tenferro_cpu_basic::unsupported_dtype_or_disabled(
                    OP,
                    tensor.dtype(),
                    "light kernel received unexpected tensor dtype",
                )
            })?;
            if typed.backend_buffer().is_some() {
                return Err(tenferro_cpu_basic::cpu_backend_buffer_error(OP));
            }
            Ok((typed.host_data()?, 0))
        }
        TensorRead::View(view) => {
            let Some(typed) = T::extract_view(view) else {
                return Err(tenferro_cpu_basic::unsupported_dtype_or_disabled(
                    OP,
                    view.dtype(),
                    "light kernel received unexpected view dtype",
                ));
            };
            if typed.backend_buffer().is_some() {
                return Err(tenferro_cpu_basic::cpu_backend_buffer_error(OP));
            }
            Ok((typed.host_storage()?, typed.offset()))
        }
    }
}

#[inline]
fn check_input_span(
    spec: &LightInputSpec,
    buf_len: usize,
    base_offset: isize,
) -> crate::Result<isize> {
    let Some((lo, hi)) = spec.span else {
        return Ok(0);
    };
    let base = i128::try_from(base_offset).unwrap_or(0);
    let eff_lo = base + lo;
    let eff_hi = base + hi;
    if eff_lo < 0 || eff_hi >= buf_len as i128 {
        return Err(crate::Error::runtime_state(
            OP,
            format!(
                "input buffer of {buf_len} elements does not cover its prepared layout (indices {eff_lo}..={eff_hi})"
            ),
        ));
    }
    Ok(base_offset.wrapping_add(spec.offset_delta))
}

#[inline]
fn debug_assert_capability_and_injectivity(
    op_kind: PrimitiveOpKind,
    dtype: DType,
    kernel: &LightKernel,
) {
    debug_assert!(
        crate::capability::cpu_capability_entry(op_kind, dtype, Some(CapabilityAxis::ReadInputs))
            .is_some(),
        "CPU capability entry vanished for ({op_kind:?}, {dtype:?})"
    );
    debug_assert!(
        is_injective_layout(&kernel.output_dims, &kernel.output_strides),
        "light kernel output layout is not injective"
    );
}

#[inline]
fn debug_assert_injectivity(kernel: &LightKernel) {
    debug_assert!(
        is_injective_layout(&kernel.output_dims, &kernel.output_strides),
        "light kernel output layout is not injective"
    );
}

// ============================================================================
// 1. Unary Analytic Light Kernels
// ============================================================================

fn prepare_unary_analytic(
    request: &LightKernelRequest<'_>,
    thread_budget: usize,
) -> Option<LightKernel> {
    if request.inputs.len() != 1 || request.input_dtypes.len() != 1 {
        return None;
    }
    let dtype = request.input_dtypes[0];
    if request.output_dtype != dtype || request.inputs[0].dims != request.output.dims {
        return None;
    }
    require_cpu_capability(request.op, OP, dtype, CapabilityAxis::ReadInputs).ok()?;
    let (len, byte_len, validated) = validate_output_layout(request.output, dtype)?;
    let input_spec = build_input_spec(&request.inputs[0])?;
    let elem_size = dtype_elem_size(dtype)?;
    let contiguous = is_unit_contiguous_same_order(
        &request.output.dims,
        &request.output.strides,
        &request.inputs[0].strides,
    );

    let strides_list: [&[isize]; 2] = [&request.output.strides, &request.inputs[0].strides];
    // SAFETY: both dims and strides match `request.output.dims`, and
    // `validate_output_layout` proved representable element count and injectivity.
    let (fused_dims, ordered_strides, KernelPlan { block, .. }) = if len <= SMALL_TENSOR_THRESHOLD {
        unsafe { build_plan_fused_small(&request.output.dims, &strides_list) }
    } else {
        unsafe { build_plan_fused(&request.output.dims, &strides_list, Some(0), elem_size) }
    };
    // SAFETY: `ordered_strides` was produced by `build_plan_fused*` for the same validated layouts.
    let costs = unsafe { compute_costs(&ordered_strides) };

    let call = select_unary_analytic_fn(request.op, dtype)?;
    let plan = UnaryAnalyticPlan {
        validated,
        contiguous,
        fused_dims,
        ordered_strides,
        block,
        costs,
        vector: VectorKernel::from_primitive_op(request.op),
        op_kind: request.op,
        dtype,
    };

    let mut inputs = TinyVec::new();
    inputs.push(input_spec);
    Some(LightKernel {
        call,
        output_dims: request.output.dims.clone(),
        output_strides: request.output.strides.clone(),
        output_len: len,
        output_byte_len: byte_len,
        output_placement: request.output_placement.clone(),
        inputs,
        thread_budget,
        plan_heap_bytes: plan.heap_bytes(),
        plan: Some(Arc::new(plan)),
    })
}

fn select_unary_analytic_fn(op: PrimitiveOpKind, dtype: DType) -> Option<LightKernelFn> {
    macro_rules! dispatch_fc {
        ($exec:ident) => {
            match dtype {
                #[cfg(feature = "dtype-f32")]
                DType::F32 => Some($exec::<f32>),
                #[cfg(feature = "dtype-f64")]
                DType::F64 => Some($exec::<f64>),
                #[cfg(feature = "dtype-c32")]
                DType::C32 => Some($exec::<Complex32>),
                #[cfg(feature = "dtype-c64")]
                DType::C64 => Some($exec::<Complex64>),
                _ => None,
            }
        };
    }
    match op {
        PrimitiveOpKind::Exp => dispatch_fc!(exec_light_exp),
        PrimitiveOpKind::Log => dispatch_fc!(exec_light_log),
        PrimitiveOpKind::Sin => dispatch_fc!(exec_light_sin),
        PrimitiveOpKind::Cos => dispatch_fc!(exec_light_cos),
        PrimitiveOpKind::Tanh => dispatch_fc!(exec_light_tanh),
        PrimitiveOpKind::Sqrt => dispatch_fc!(exec_light_sqrt),
        PrimitiveOpKind::Rsqrt => dispatch_fc!(exec_light_rsqrt),
        PrimitiveOpKind::Expm1 => dispatch_fc!(exec_light_expm1),
        PrimitiveOpKind::Log1p => dispatch_fc!(exec_light_log1p),
        PrimitiveOpKind::Erf => match dtype {
            #[cfg(feature = "dtype-f32")]
            DType::F32 => Some(exec_light_erf::<f32>),
            #[cfg(feature = "dtype-f64")]
            DType::F64 => Some(exec_light_erf::<f64>),
            _ => None,
        },
        PrimitiveOpKind::Erfc => match dtype {
            #[cfg(feature = "dtype-f32")]
            DType::F32 => Some(exec_light_erfc::<f32>),
            #[cfg(feature = "dtype-f64")]
            DType::F64 => Some(exec_light_erfc::<f64>),
            _ => None,
        },
        _ => None,
    }
}

fn run_unary_analytic_inner<T: LightReadScalar>(
    engine_any: &mut dyn Any,
    kernel: &LightKernel,
    reads: &[TensorRead<'_>],
    scalar_fn: fn(T) -> T,
) -> tenferro_runtime::Result<Option<Tensor>> {
    let Some(engine) = downcast_cpu_engine(engine_any) else {
        return Ok(None);
    };
    debug_assert!(!engine.broken, "light kernel entered on broken CpuEngine");
    if engine.thread_budget().get() != kernel.thread_budget {
        return Ok(None);
    }
    let Some(plan) = kernel
        .plan
        .as_deref()
        .and_then(|p| p.downcast_ref::<UnaryAnalyticPlan>())
    else {
        return Ok(None);
    };
    debug_assert_capability_and_injectivity(plan.op_kind, plan.dtype, kernel);

    let (src_slice, base_offset) = read_host_slice_and_offset::<T>(&reads[0])?;
    let eff_offset = check_input_span(&kernel.inputs[0], src_slice.len(), base_offset)?;

    let (exec_bundle, buffers, _, _) = engine.parts();
    let exec = exec_bundle.into_token();
    // SAFETY: output metadata was validated once at build time.
    let mut exec = exec;
    let mut out = unsafe {
        PooledUninitOutput::<T>::new_prevalidated(
            buffers,
            kernel.output_dims.clone(),
            kernel.output_strides.clone(),
            kernel.output_len,
            kernel.output_byte_len,
        )?
    };
    out.touch_fresh_pages(&mut exec);

    if kernel.output_len > 0 {
        let vector = plan.vector;
        let is_par = parallel_width(&exec, KernelClass::Map, kernel.output_len).get() > 1;
        if plan.contiguous && !is_par {
            let start = eff_offset as usize;
            let src_flat = &src_slice[start..start + kernel.output_len];
            let dst_flat = out.as_uninit_slice_mut();
            if !simd_math::apply(vector, src_flat, dst_flat) {
                for (dst, &src) in dst_flat.iter_mut().zip(src_flat.iter()) {
                    dst.write(scalar_fn(src));
                }
            }
        } else {
            let _ = plan.validated;
            // SAFETY: `check_input_span` proved `eff_offset` and all reachable
            // offsets stay within `src_slice`; `out` owns `kernel.output_len`
            // elements matching `kernel.output_dims`/`output_strides`, proven
            // injective by `plan.validated`.
            let dst_ptr = out.as_uninit_slice_mut().as_mut_ptr();
            let src_ptr = unsafe { src_slice.as_ptr().offset(eff_offset) };
            let apply_block =
                |dp: *mut MaybeUninit<T>, ds: isize, sp: *const T, ss: isize, len: usize| {
                    if ds == 1 && ss == 1 {
                        // SAFETY: unit-stride run of `len` elements inside proven bounds.
                        let s = unsafe { std::slice::from_raw_parts(sp, len) };
                        let d = unsafe { std::slice::from_raw_parts_mut(dp, len) };
                        if simd_math::apply(vector, s, d) {
                            return;
                        }
                        for i in 0..len {
                            d[i].write(scalar_fn(s[i]));
                        }
                    } else {
                        for i in 0..len {
                            // SAFETY: every offset in the prevalidated block is in bounds.
                            unsafe {
                                let v = *sp.offset(i as isize * ss);
                                (*dp.offset(i as isize * ds)).write(scalar_fn(v));
                            }
                        }
                    }
                };
            let initial_offsets = [0isize; 2];
            if is_par {
                let dst_send = SendPtr(dst_ptr);
                let src_send = SendPtr(src_ptr as *mut T);
                // SAFETY: `plan` was compiled from the validated injective
                // destination layout and bounded source layout; partitions are
                // disjoint in `dst`.
                unsafe {
                    mapreduce_threaded(
                        &plan.fused_dims,
                        &plan.block,
                        &plan.ordered_strides,
                        &initial_offsets,
                        &plan.costs,
                        KernelClass::Map,
                        exec,
                        &|dims, blocks, strides_list, offsets| {
                            for_each_inner_block_preordered(
                                dims,
                                blocks,
                                strides_list,
                                offsets,
                                |blk_offsets, len, blk_strides| {
                                    let dp = dst_send.as_ptr().offset(blk_offsets[0]);
                                    let sp = src_send.as_const().offset(blk_offsets[1]);
                                    apply_block(dp, blk_strides[0], sp, blk_strides[1], len);
                                    Ok(())
                                },
                            )
                        },
                    )
                }
                .map_err(|err| crate::Error::backend_source(OP, err))?;
            } else {
                // SAFETY: same validated bounds and injective destination as above.
                unsafe {
                    for_each_inner_block_preordered(
                        &plan.fused_dims,
                        &plan.block,
                        &plan.ordered_strides,
                        &initial_offsets,
                        |blk_offsets, len, blk_strides| {
                            let dp = dst_ptr.offset(blk_offsets[0]);
                            let sp = src_ptr.offset(blk_offsets[1]);
                            apply_block(dp, blk_strides[0], sp, blk_strides[1], len);
                            Ok(())
                        },
                    )
                }
                .map_err(|err| crate::Error::backend_source(OP, err))?;
            }
        }
    }

    // SAFETY: every logical element of `out` has been initialized above.
    let typed = unsafe { out.assume_init_recycled()? };
    Ok(Some(T::typed_tensor_into_tensor(typed)))
}

macro_rules! define_light_unary_analytic {
    ($fn_name:ident, $bound:path, $method:path) => {
        fn $fn_name<T: LightReadScalar + $bound>(
            engine: &mut dyn Any,
            kernel: &LightKernel,
            reads: &[TensorRead<'_>],
        ) -> tenferro_runtime::Result<Option<Tensor>> {
            run_unary_analytic_inner::<T>(engine, kernel, reads, $method)
        }
    };
}

define_light_unary_analytic!(
    exec_light_exp,
    UnaryAnalyticElem,
    UnaryAnalyticElem::exp_elem
);
define_light_unary_analytic!(
    exec_light_log,
    UnaryAnalyticElem,
    UnaryAnalyticElem::log_elem
);
define_light_unary_analytic!(
    exec_light_sin,
    UnaryAnalyticElem,
    UnaryAnalyticElem::sin_elem
);
define_light_unary_analytic!(
    exec_light_cos,
    UnaryAnalyticElem,
    UnaryAnalyticElem::cos_elem
);
define_light_unary_analytic!(
    exec_light_tanh,
    UnaryAnalyticElem,
    UnaryAnalyticElem::tanh_elem
);
define_light_unary_analytic!(
    exec_light_sqrt,
    UnaryAnalyticElem,
    UnaryAnalyticElem::sqrt_elem
);
define_light_unary_analytic!(
    exec_light_rsqrt,
    UnaryAnalyticElem,
    UnaryAnalyticElem::rsqrt_elem
);
define_light_unary_analytic!(
    exec_light_expm1,
    UnaryAnalyticElem,
    UnaryAnalyticElem::expm1_elem
);
define_light_unary_analytic!(
    exec_light_log1p,
    UnaryAnalyticElem,
    UnaryAnalyticElem::log1p_elem
);
define_light_unary_analytic!(exec_light_erf, RealAnalyticElem, RealAnalyticElem::erf_elem);
define_light_unary_analytic!(
    exec_light_erfc,
    RealAnalyticElem,
    RealAnalyticElem::erfc_elem
);

// ============================================================================
// 2. Unary Basic Elementwise Light Kernels (Neg, Conj, Abs, Sign)
// ============================================================================

fn prepare_unary_basic(
    request: &LightKernelRequest<'_>,
    thread_budget: usize,
) -> Option<LightKernel> {
    if request.inputs.len() != 1 || request.input_dtypes.len() != 1 {
        return None;
    }
    let in_dtype = request.input_dtypes[0];
    let out_dtype = request.output_dtype;
    if request.inputs[0].dims != request.output.dims {
        return None;
    }
    require_cpu_capability(request.op, OP, in_dtype, CapabilityAxis::ReadInputs).ok()?;
    let (len, byte_len, validated) = validate_output_layout(request.output, out_dtype)?;
    let input_spec = build_input_spec(&request.inputs[0])?;
    let contiguous = is_unit_contiguous_same_order(
        &request.output.dims,
        &request.output.strides,
        &request.inputs[0].strides,
    );
    let call = select_unary_basic_fn(request.op, in_dtype, out_dtype)?;
    let plan = ElementwisePlan {
        validated,
        contiguous,
        op_kind: request.op,
        dtype: in_dtype,
        rhs_is_scalar: false,
        broadcast_strides: None,
    };
    let mut inputs = TinyVec::new();
    inputs.push(input_spec);
    Some(LightKernel {
        call,
        output_dims: request.output.dims.clone(),
        output_strides: request.output.strides.clone(),
        output_len: len,
        output_byte_len: byte_len,
        output_placement: request.output_placement.clone(),
        inputs,
        thread_budget,
        plan_heap_bytes: plan.heap_bytes(),
        plan: Some(Arc::new(plan)),
    })
}

fn select_unary_basic_fn(
    op: PrimitiveOpKind,
    in_dtype: DType,
    out_dtype: DType,
) -> Option<LightKernelFn> {
    match (op, in_dtype, out_dtype) {
        #[cfg(feature = "dtype-f32")]
        (PrimitiveOpKind::Neg, DType::F32, DType::F32) => {
            Some(exec_unary_map::<f32, f32, NegRealF32>)
        }
        #[cfg(feature = "dtype-f64")]
        (PrimitiveOpKind::Neg, DType::F64, DType::F64) => {
            Some(exec_unary_map::<f64, f64, NegRealF64>)
        }
        #[cfg(feature = "dtype-i32")]
        (PrimitiveOpKind::Neg, DType::I32, DType::I32) => {
            Some(exec_unary_map::<i32, i32, NegIntI32>)
        }
        #[cfg(feature = "dtype-i64")]
        (PrimitiveOpKind::Neg, DType::I64, DType::I64) => {
            Some(exec_unary_map::<i64, i64, NegIntI64>)
        }
        #[cfg(feature = "dtype-c32")]
        (PrimitiveOpKind::Neg, DType::C32, DType::C32) => {
            Some(exec_unary_map::<Complex32, Complex32, NegC32>)
        }
        #[cfg(feature = "dtype-c64")]
        (PrimitiveOpKind::Neg, DType::C64, DType::C64) => {
            Some(exec_unary_map::<Complex64, Complex64, NegC64>)
        }

        #[cfg(feature = "dtype-f32")]
        (PrimitiveOpKind::Conj, DType::F32, DType::F32) => Some(exec_unary_map::<f32, f32, IdF32>),
        #[cfg(feature = "dtype-f64")]
        (PrimitiveOpKind::Conj, DType::F64, DType::F64) => Some(exec_unary_map::<f64, f64, IdF64>),
        #[cfg(feature = "dtype-c32")]
        (PrimitiveOpKind::Conj, DType::C32, DType::C32) => {
            Some(exec_unary_map::<Complex32, Complex32, ConjC32>)
        }
        #[cfg(feature = "dtype-c64")]
        (PrimitiveOpKind::Conj, DType::C64, DType::C64) => {
            Some(exec_unary_map::<Complex64, Complex64, ConjC64>)
        }

        #[cfg(feature = "dtype-f32")]
        (PrimitiveOpKind::Abs, DType::F32, DType::F32) => Some(exec_unary_map::<f32, f32, AbsF32>),
        #[cfg(feature = "dtype-f64")]
        (PrimitiveOpKind::Abs, DType::F64, DType::F64) => Some(exec_unary_map::<f64, f64, AbsF64>),
        #[cfg(feature = "dtype-i32")]
        (PrimitiveOpKind::Abs, DType::I32, DType::I32) => Some(exec_unary_map::<i32, i32, AbsI32>),
        #[cfg(feature = "dtype-i64")]
        (PrimitiveOpKind::Abs, DType::I64, DType::I64) => Some(exec_unary_map::<i64, i64, AbsI64>),
        #[cfg(all(feature = "dtype-c32", feature = "dtype-f32"))]
        (PrimitiveOpKind::Abs, DType::C32, DType::F32) => {
            Some(exec_unary_map::<Complex32, f32, AbsC32>)
        }
        #[cfg(all(feature = "dtype-c64", feature = "dtype-f64"))]
        (PrimitiveOpKind::Abs, DType::C64, DType::F64) => {
            Some(exec_unary_map::<Complex64, f64, AbsC64>)
        }

        #[cfg(feature = "dtype-f32")]
        (PrimitiveOpKind::Sign, DType::F32, DType::F32) => {
            Some(exec_unary_map::<f32, f32, SignF32>)
        }
        #[cfg(feature = "dtype-f64")]
        (PrimitiveOpKind::Sign, DType::F64, DType::F64) => {
            Some(exec_unary_map::<f64, f64, SignF64>)
        }
        #[cfg(feature = "dtype-i32")]
        (PrimitiveOpKind::Sign, DType::I32, DType::I32) => {
            Some(exec_unary_map::<i32, i32, SignI32>)
        }
        #[cfg(feature = "dtype-i64")]
        (PrimitiveOpKind::Sign, DType::I64, DType::I64) => {
            Some(exec_unary_map::<i64, i64, SignI64>)
        }
        #[cfg(feature = "dtype-c32")]
        (PrimitiveOpKind::Sign, DType::C32, DType::C32) => {
            Some(exec_unary_map::<Complex32, Complex32, SignC32>)
        }
        #[cfg(feature = "dtype-c64")]
        (PrimitiveOpKind::Sign, DType::C64, DType::C64) => {
            Some(exec_unary_map::<Complex64, Complex64, SignC64>)
        }

        _ => None,
    }
}

trait UnaryOpTag<I, O> {
    fn apply(x: I) -> O;
}

macro_rules! define_unary_tag {
    ($name:ident, $in_ty:ty, $out_ty:ty, |$x:ident| $body:expr) => {
        struct $name;
        impl UnaryOpTag<$in_ty, $out_ty> for $name {
            #[inline(always)]
            fn apply($x: $in_ty) -> $out_ty {
                $body
            }
        }
    };
}

#[cfg(feature = "dtype-f32")]
define_unary_tag!(NegRealF32, f32, f32, |x| -x);
#[cfg(feature = "dtype-f64")]
define_unary_tag!(NegRealF64, f64, f64, |x| -x);
#[cfg(feature = "dtype-i32")]
define_unary_tag!(NegIntI32, i32, i32, |x| x.wrapping_neg());
#[cfg(feature = "dtype-i64")]
define_unary_tag!(NegIntI64, i64, i64, |x| x.wrapping_neg());
#[cfg(feature = "dtype-c32")]
define_unary_tag!(NegC32, Complex32, Complex32, |x| -x);
#[cfg(feature = "dtype-c64")]
define_unary_tag!(NegC64, Complex64, Complex64, |x| -x);

#[cfg(feature = "dtype-f32")]
define_unary_tag!(IdF32, f32, f32, |x| x);
#[cfg(feature = "dtype-f64")]
define_unary_tag!(IdF64, f64, f64, |x| x);
#[cfg(feature = "dtype-c32")]
define_unary_tag!(ConjC32, Complex32, Complex32, |x| x.conj());
#[cfg(feature = "dtype-c64")]
define_unary_tag!(ConjC64, Complex64, Complex64, |x| x.conj());

#[cfg(feature = "dtype-f32")]
define_unary_tag!(AbsF32, f32, f32, |x| x.abs());
#[cfg(feature = "dtype-f64")]
define_unary_tag!(AbsF64, f64, f64, |x| x.abs());
#[cfg(feature = "dtype-i32")]
define_unary_tag!(AbsI32, i32, i32, |x| x.wrapping_abs());
#[cfg(feature = "dtype-i64")]
define_unary_tag!(AbsI64, i64, i64, |x| x.wrapping_abs());
#[cfg(all(feature = "dtype-c32", feature = "dtype-f32"))]
define_unary_tag!(AbsC32, Complex32, f32, |x| x.norm());
#[cfg(all(feature = "dtype-c64", feature = "dtype-f64"))]
define_unary_tag!(AbsC64, Complex64, f64, |x| x.norm());

#[cfg(feature = "dtype-f32")]
define_unary_tag!(SignF32, f32, f32, |x| if x == 0.0 {
    0.0
} else {
    x.signum()
});
#[cfg(feature = "dtype-f64")]
define_unary_tag!(SignF64, f64, f64, |x| if x == 0.0 {
    0.0
} else {
    x.signum()
});
#[cfg(feature = "dtype-i32")]
define_unary_tag!(SignI32, i32, i32, |x| x.signum());
#[cfg(feature = "dtype-i64")]
define_unary_tag!(SignI64, i64, i64, |x| x.signum());
#[cfg(feature = "dtype-c32")]
define_unary_tag!(SignC32, Complex32, Complex32, |x| {
    if x.re == 0.0 && x.im == 0.0 {
        Complex32::new(0.0, 0.0)
    } else {
        let norm = x.norm();
        Complex32::new(x.re / norm, x.im / norm)
    }
});
#[cfg(feature = "dtype-c64")]
define_unary_tag!(SignC64, Complex64, Complex64, |x| {
    if x.re == 0.0 && x.im == 0.0 {
        Complex64::new(0.0, 0.0)
    } else {
        let norm = x.norm();
        Complex64::new(x.re / norm, x.im / norm)
    }
});

fn exec_unary_map<I, O, Op>(
    engine_any: &mut dyn Any,
    kernel: &LightKernel,
    reads: &[TensorRead<'_>],
) -> tenferro_runtime::Result<Option<Tensor>>
where
    I: LightReadScalar,
    O: LightReadScalar,
    Op: UnaryOpTag<I, O>,
{
    let Some(engine) = downcast_cpu_engine(engine_any) else {
        return Ok(None);
    };
    debug_assert!(!engine.broken, "light kernel entered on broken CpuEngine");
    if engine.thread_budget().get() != kernel.thread_budget {
        return Ok(None);
    }
    let Some(plan) = kernel
        .plan
        .as_deref()
        .and_then(|p| p.downcast_ref::<ElementwisePlan>())
    else {
        return Ok(None);
    };
    debug_assert_capability_and_injectivity(plan.op_kind, plan.dtype, kernel);

    let (src_slice, base_offset) = read_host_slice_and_offset::<I>(&reads[0])?;
    let eff_offset = check_input_span(&kernel.inputs[0], src_slice.len(), base_offset)?;

    let (exec_bundle, buffers, _, _) = engine.parts();
    let exec = exec_bundle.into_token();
    // SAFETY: output metadata was validated once at build time.
    let mut exec = exec;
    let mut out = unsafe {
        PooledUninitOutput::<O>::new_prevalidated(
            buffers,
            kernel.output_dims.clone(),
            kernel.output_strides.clone(),
            kernel.output_len,
            kernel.output_byte_len,
        )?
    };
    out.touch_fresh_pages(&mut exec);
    if kernel.output_len > 0 {
        let is_par = parallel_width(&exec, KernelClass::Map, kernel.output_len).get() > 1;
        if plan.contiguous && !is_par {
            let start = eff_offset as usize;
            let src_flat = &src_slice[start..start + kernel.output_len];
            let dst_flat = out.as_uninit_slice_mut();
            for (dst, &src) in dst_flat.iter_mut().zip(src_flat.iter()) {
                dst.write(Op::apply(src));
            }
        } else {
            // SAFETY: input span checked above; output layout proven injective at build time.
            let src_view: StridedView<'_, I> = unsafe {
                StridedView::new_unchecked(
                    src_slice,
                    &kernel.inputs[0].dims,
                    &kernel.inputs[0].strides,
                    eff_offset,
                )
            };
            let mut dst_view = unsafe { out.as_uninit_view_mut_unchecked() };
            unsafe {
                map_into_validated(
                    &mut dst_view,
                    &src_view,
                    |x| MaybeUninit::new(Op::apply(x)),
                    plan.validated,
                    exec,
                )
            }
            .map_err(|err| crate::Error::backend_source(OP, err))?;
        }
    }
    // SAFETY: every logical element of `out` has been initialized above.
    let typed = unsafe { out.assume_init_recycled()? };
    Ok(Some(O::typed_tensor_into_tensor(typed)))
}

// ============================================================================
// 3. Binary Elementwise Light Kernels
// ============================================================================

fn prepare_binary(request: &LightKernelRequest<'_>, thread_budget: usize) -> Option<LightKernel> {
    if request.inputs.len() != 2 || request.input_dtypes.len() != 2 {
        return None;
    }
    let dtype = request.input_dtypes[0];
    if request.input_dtypes[1] != dtype || request.output_dtype != dtype {
        return None;
    }
    require_cpu_capability(request.op, OP, dtype, CapabilityAxis::ReadInputs).ok()?;
    let (len, byte_len, validated) = validate_output_layout(request.output, dtype)?;

    // Support same-shape binary ops, plus rank-0 scalar broadcast for ops that
    // allow it (`Add`/`Sub`/`Mul`/`Div`/`Rem`/`Pow`).
    let allow_scalar_broadcast = !matches!(
        request.op,
        PrimitiveOpKind::Maximum | PrimitiveOpKind::Minimum
    );
    let mut specs: TinyVec<[LightInputSpec; 2]> = TinyVec::new();
    for inp in request.inputs {
        let mut spec = build_input_spec(inp)?;
        if spec.dims != request.output.dims {
            if allow_scalar_broadcast && spec.dims.is_empty() {
                spec.dims = request.output.dims.clone();
                spec.strides = StrideVec::new();
                spec.strides.resize(request.output.dims.len(), 0isize);
                // Keep `spec.span` = `Some((offset_delta, offset_delta))` so the
                // single scalar element is always bounds-checked!
            } else {
                return None;
            }
        }
        specs.push(spec);
    }

    let contiguous = is_unit_contiguous_same_order(
        &request.output.dims,
        &request.output.strides,
        &specs[0].strides,
    ) && is_unit_contiguous_same_order(
        &request.output.dims,
        &request.output.strides,
        &specs[1].strides,
    );

    let rhs_is_scalar = request.inputs[1].dims.is_empty();
    let call = select_binary_fn(request.op, dtype)?;
    let plan = ElementwisePlan {
        validated,
        contiguous,
        op_kind: request.op,
        dtype,
        rhs_is_scalar,
        broadcast_strides: None,
    };
    Some(LightKernel {
        call,
        output_dims: request.output.dims.clone(),
        output_strides: request.output.strides.clone(),
        output_len: len,
        output_byte_len: byte_len,
        output_placement: request.output_placement.clone(),
        inputs: specs,
        thread_budget,
        plan_heap_bytes: plan.heap_bytes(),
        plan: Some(Arc::new(plan)),
    })
}

trait BinaryOpTag<T> {
    fn apply(lhs: T, rhs: T) -> T;
}

macro_rules! define_binary_tag {
    ($name:ident, $ty:ty, |$a:ident, $b:ident| $body:expr) => {
        struct $name;
        impl BinaryOpTag<$ty> for $name {
            #[inline(always)]
            fn apply($a: $ty, $b: $ty) -> $ty {
                $body
            }
        }
    };
}

#[cfg(feature = "dtype-f32")]
define_binary_tag!(AddF32, f32, |a, b| a + b);
#[cfg(feature = "dtype-f64")]
define_binary_tag!(AddF64, f64, |a, b| a + b);
#[cfg(feature = "dtype-i32")]
define_binary_tag!(AddI32, i32, |a, b| a.wrapping_add(b));
#[cfg(feature = "dtype-i64")]
define_binary_tag!(AddI64, i64, |a, b| a.wrapping_add(b));
#[cfg(feature = "dtype-c32")]
define_binary_tag!(AddC32, Complex32, |a, b| a + b);
#[cfg(feature = "dtype-c64")]
define_binary_tag!(AddC64, Complex64, |a, b| a + b);

#[cfg(feature = "dtype-f32")]
define_binary_tag!(SubF32, f32, |a, b| a - b);
#[cfg(feature = "dtype-f64")]
define_binary_tag!(SubF64, f64, |a, b| a - b);
#[cfg(feature = "dtype-i32")]
define_binary_tag!(SubI32, i32, |a, b| a.wrapping_sub(b));
#[cfg(feature = "dtype-i64")]
define_binary_tag!(SubI64, i64, |a, b| a.wrapping_sub(b));
#[cfg(feature = "dtype-c32")]
define_binary_tag!(SubC32, Complex32, |a, b| a - b);
#[cfg(feature = "dtype-c64")]
define_binary_tag!(SubC64, Complex64, |a, b| a - b);

#[cfg(feature = "dtype-f32")]
define_binary_tag!(MulF32, f32, |a, b| a * b);
#[cfg(feature = "dtype-f64")]
define_binary_tag!(MulF64, f64, |a, b| a * b);
#[cfg(feature = "dtype-i32")]
define_binary_tag!(MulI32, i32, |a, b| a.wrapping_mul(b));
#[cfg(feature = "dtype-i64")]
define_binary_tag!(MulI64, i64, |a, b| a.wrapping_mul(b));
#[cfg(feature = "dtype-c32")]
define_binary_tag!(MulC32, Complex32, |a, b| a * b);
#[cfg(feature = "dtype-c64")]
define_binary_tag!(MulC64, Complex64, |a, b| a * b);

#[cfg(feature = "dtype-f32")]
define_binary_tag!(DivF32, f32, |a, b| a / b);
#[cfg(feature = "dtype-f64")]
define_binary_tag!(DivF64, f64, |a, b| a / b);
#[cfg(feature = "dtype-c32")]
define_binary_tag!(DivC32, Complex32, |a, b| {
    strided_basic::robust_complex_divide_f32(a, b)
});
#[cfg(feature = "dtype-c64")]
define_binary_tag!(DivC64, Complex64, |a, b| {
    strided_basic::robust_complex_divide_f64(a, b)
});
#[cfg(feature = "dtype-i32")]
define_binary_tag!(DivI32, i32, |a, b| a.wrapping_div(b));
#[cfg(feature = "dtype-i64")]
define_binary_tag!(DivI64, i64, |a, b| a.wrapping_div(b));

#[cfg(feature = "dtype-f32")]
define_binary_tag!(RemF32, f32, |a, b| a % b);
#[cfg(feature = "dtype-f64")]
define_binary_tag!(RemF64, f64, |a, b| a % b);
#[cfg(feature = "dtype-i32")]
define_binary_tag!(RemI32, i32, |a, b| a.wrapping_rem(b));
#[cfg(feature = "dtype-i64")]
define_binary_tag!(RemI64, i64, |a, b| a.wrapping_rem(b));

#[cfg(feature = "dtype-f32")]
define_binary_tag!(MaxF32, f32, |a, b| strided_basic::nan_propagating_maximum(
    a, b
));
#[cfg(feature = "dtype-f64")]
define_binary_tag!(MaxF64, f64, |a, b| strided_basic::nan_propagating_maximum(
    a, b
));
#[cfg(feature = "dtype-i32")]
define_binary_tag!(MaxI32, i32, |a, b| a.max(b));
#[cfg(feature = "dtype-i64")]
define_binary_tag!(MaxI64, i64, |a, b| a.max(b));

#[cfg(feature = "dtype-f32")]
define_binary_tag!(MinF32, f32, |a, b| strided_basic::nan_propagating_minimum(
    a, b
));
#[cfg(feature = "dtype-f64")]
define_binary_tag!(MinF64, f64, |a, b| strided_basic::nan_propagating_minimum(
    a, b
));
#[cfg(feature = "dtype-i32")]
define_binary_tag!(MinI32, i32, |a, b| a.min(b));
#[cfg(feature = "dtype-i64")]
define_binary_tag!(MinI64, i64, |a, b| a.min(b));

#[cfg(feature = "dtype-f32")]
define_binary_tag!(PowF32, f32, |a, b| PowElem::pow_elem(a, b));
#[cfg(feature = "dtype-f64")]
define_binary_tag!(PowF64, f64, |a, b| PowElem::pow_elem(a, b));
#[cfg(feature = "dtype-c32")]
define_binary_tag!(PowC32, Complex32, |a, b| PowElem::pow_elem(a, b));
#[cfg(feature = "dtype-c64")]
define_binary_tag!(PowC64, Complex64, |a, b| PowElem::pow_elem(a, b));
#[cfg(feature = "dtype-i32")]
define_binary_tag!(PowI32, i32, |a, b| PowElem::pow_elem(a, b));
#[cfg(feature = "dtype-i64")]
define_binary_tag!(PowI64, i64, |a, b| PowElem::pow_elem(a, b));

#[cfg(feature = "dtype-f32")]
define_binary_tag!(XlogyF32, f32, |a, b| RealAnalyticElem::xlogy_elem(a, b));
#[cfg(feature = "dtype-f64")]
define_binary_tag!(XlogyF64, f64, |a, b| RealAnalyticElem::xlogy_elem(a, b));

fn select_binary_fn(op: PrimitiveOpKind, dtype: DType) -> Option<LightKernelFn> {
    match (op, dtype) {
        #[cfg(feature = "dtype-f32")]
        (PrimitiveOpKind::Add, DType::F32) => Some(exec_binary_zip::<f32, AddF32>),
        #[cfg(feature = "dtype-f64")]
        (PrimitiveOpKind::Add, DType::F64) => Some(exec_binary_zip::<f64, AddF64>),
        #[cfg(feature = "dtype-i32")]
        (PrimitiveOpKind::Add, DType::I32) => Some(exec_binary_zip::<i32, AddI32>),
        #[cfg(feature = "dtype-i64")]
        (PrimitiveOpKind::Add, DType::I64) => Some(exec_binary_zip::<i64, AddI64>),
        #[cfg(feature = "dtype-c32")]
        (PrimitiveOpKind::Add, DType::C32) => Some(exec_binary_zip::<Complex32, AddC32>),
        #[cfg(feature = "dtype-c64")]
        (PrimitiveOpKind::Add, DType::C64) => Some(exec_binary_zip::<Complex64, AddC64>),

        #[cfg(feature = "dtype-f32")]
        (PrimitiveOpKind::Sub, DType::F32) => Some(exec_binary_zip::<f32, SubF32>),
        #[cfg(feature = "dtype-f64")]
        (PrimitiveOpKind::Sub, DType::F64) => Some(exec_binary_zip::<f64, SubF64>),
        #[cfg(feature = "dtype-i32")]
        (PrimitiveOpKind::Sub, DType::I32) => Some(exec_binary_zip::<i32, SubI32>),
        #[cfg(feature = "dtype-i64")]
        (PrimitiveOpKind::Sub, DType::I64) => Some(exec_binary_zip::<i64, SubI64>),
        #[cfg(feature = "dtype-c32")]
        (PrimitiveOpKind::Sub, DType::C32) => Some(exec_binary_zip::<Complex32, SubC32>),
        #[cfg(feature = "dtype-c64")]
        (PrimitiveOpKind::Sub, DType::C64) => Some(exec_binary_zip::<Complex64, SubC64>),

        #[cfg(feature = "dtype-f32")]
        (PrimitiveOpKind::Mul, DType::F32) => Some(exec_binary_zip::<f32, MulF32>),
        #[cfg(feature = "dtype-f64")]
        (PrimitiveOpKind::Mul, DType::F64) => Some(exec_binary_zip::<f64, MulF64>),
        #[cfg(feature = "dtype-i32")]
        (PrimitiveOpKind::Mul, DType::I32) => Some(exec_binary_zip::<i32, MulI32>),
        #[cfg(feature = "dtype-i64")]
        (PrimitiveOpKind::Mul, DType::I64) => Some(exec_binary_zip::<i64, MulI64>),
        #[cfg(feature = "dtype-c32")]
        (PrimitiveOpKind::Mul, DType::C32) => Some(exec_binary_zip::<Complex32, MulC32>),
        #[cfg(feature = "dtype-c64")]
        (PrimitiveOpKind::Mul, DType::C64) => Some(exec_binary_zip::<Complex64, MulC64>),

        #[cfg(feature = "dtype-f32")]
        (PrimitiveOpKind::Div, DType::F32) => Some(exec_binary_zip::<f32, DivF32>),
        #[cfg(feature = "dtype-f64")]
        (PrimitiveOpKind::Div, DType::F64) => Some(exec_binary_zip::<f64, DivF64>),
        #[cfg(feature = "dtype-c32")]
        (PrimitiveOpKind::Div, DType::C32) => Some(exec_binary_zip::<Complex32, DivC32>),
        #[cfg(feature = "dtype-c64")]
        (PrimitiveOpKind::Div, DType::C64) => Some(exec_binary_zip::<Complex64, DivC64>),
        #[cfg(feature = "dtype-i32")]
        (PrimitiveOpKind::Div, DType::I32) => Some(exec_binary_int_div::<i32, DivI32>),
        #[cfg(feature = "dtype-i64")]
        (PrimitiveOpKind::Div, DType::I64) => Some(exec_binary_int_div::<i64, DivI64>),

        #[cfg(feature = "dtype-f32")]
        (PrimitiveOpKind::Rem, DType::F32) => Some(exec_binary_zip::<f32, RemF32>),
        #[cfg(feature = "dtype-f64")]
        (PrimitiveOpKind::Rem, DType::F64) => Some(exec_binary_zip::<f64, RemF64>),
        #[cfg(feature = "dtype-i32")]
        (PrimitiveOpKind::Rem, DType::I32) => Some(exec_binary_int_div::<i32, RemI32>),
        #[cfg(feature = "dtype-i64")]
        (PrimitiveOpKind::Rem, DType::I64) => Some(exec_binary_int_div::<i64, RemI64>),

        #[cfg(feature = "dtype-f32")]
        (PrimitiveOpKind::Maximum, DType::F32) => Some(exec_binary_zip::<f32, MaxF32>),
        #[cfg(feature = "dtype-f64")]
        (PrimitiveOpKind::Maximum, DType::F64) => Some(exec_binary_zip::<f64, MaxF64>),
        #[cfg(feature = "dtype-i32")]
        (PrimitiveOpKind::Maximum, DType::I32) => Some(exec_binary_zip::<i32, MaxI32>),
        #[cfg(feature = "dtype-i64")]
        (PrimitiveOpKind::Maximum, DType::I64) => Some(exec_binary_zip::<i64, MaxI64>),

        #[cfg(feature = "dtype-f32")]
        (PrimitiveOpKind::Minimum, DType::F32) => Some(exec_binary_zip::<f32, MinF32>),
        #[cfg(feature = "dtype-f64")]
        (PrimitiveOpKind::Minimum, DType::F64) => Some(exec_binary_zip::<f64, MinF64>),
        #[cfg(feature = "dtype-i32")]
        (PrimitiveOpKind::Minimum, DType::I32) => Some(exec_binary_zip::<i32, MinI32>),
        #[cfg(feature = "dtype-i64")]
        (PrimitiveOpKind::Minimum, DType::I64) => Some(exec_binary_zip::<i64, MinI64>),

        #[cfg(feature = "dtype-f32")]
        (PrimitiveOpKind::Pow, DType::F32) => Some(exec_binary_zip::<f32, PowF32>),
        #[cfg(feature = "dtype-f64")]
        (PrimitiveOpKind::Pow, DType::F64) => Some(exec_binary_zip::<f64, PowF64>),
        #[cfg(feature = "dtype-c32")]
        (PrimitiveOpKind::Pow, DType::C32) => Some(exec_binary_zip::<Complex32, PowC32>),
        #[cfg(feature = "dtype-c64")]
        (PrimitiveOpKind::Pow, DType::C64) => Some(exec_binary_zip::<Complex64, PowC64>),
        #[cfg(feature = "dtype-i32")]
        (PrimitiveOpKind::Pow, DType::I32) => Some(exec_binary_int_pow::<i32, PowI32>),
        #[cfg(feature = "dtype-i64")]
        (PrimitiveOpKind::Pow, DType::I64) => Some(exec_binary_int_pow::<i64, PowI64>),

        #[cfg(feature = "dtype-f32")]
        (PrimitiveOpKind::Xlogy, DType::F32) => Some(exec_binary_zip::<f32, XlogyF32>),
        #[cfg(feature = "dtype-f64")]
        (PrimitiveOpKind::Xlogy, DType::F64) => Some(exec_binary_zip::<f64, XlogyF64>),

        _ => None,
    }
}

fn exec_binary_zip<T, Op>(
    engine_any: &mut dyn Any,
    kernel: &LightKernel,
    reads: &[TensorRead<'_>],
) -> tenferro_runtime::Result<Option<Tensor>>
where
    T: LightReadScalar,
    Op: BinaryOpTag<T>,
{
    exec_binary_zip_with_preflight::<T, Op>(engine_any, kernel, reads, |_, _, _, _| Ok(()))
}

#[cfg(any(feature = "dtype-i32", feature = "dtype-i64"))]
fn exec_binary_int_div<T, Op>(
    engine_any: &mut dyn Any,
    kernel: &LightKernel,
    reads: &[TensorRead<'_>],
) -> tenferro_runtime::Result<Option<Tensor>>
where
    T: LightReadScalar + num_traits::Zero + PartialEq,
    Op: BinaryOpTag<T>,
{
    exec_binary_zip_with_preflight::<T, Op>(
        engine_any,
        kernel,
        reads,
        |rhs_view, op_kind, rhs_is_scalar, exec| {
            // Match `integer_division_with_pool`: a rank-0 zero divisor is refused
            // even on an empty output, and any zero in a non-empty divisor is refused.
            let is_zero = if rhs_is_scalar {
                let off = rhs_view.offset();
                off >= 0
                    && (off as usize) < rhs_view.data().len()
                    && rhs_view.data()[off as usize] == T::zero()
            } else if rhs_view.is_empty() {
                false
            } else {
                strided_kernel::reduce(rhs_view, |v| v == T::zero(), |a, b| a || b, false, exec)
                    .map_err(|err| crate::Error::backend_source(OP, err))?
            };
            if is_zero {
                let op_name = if op_kind == PrimitiveOpKind::Rem {
                    "rem"
                } else {
                    "div"
                };
                return Err(tenferro_cpu_basic::cpu_division_by_zero(op_name, T::dtype()).into());
            }
            Ok(())
        },
    )
}

#[cfg(any(feature = "dtype-i32", feature = "dtype-i64"))]
fn exec_binary_int_pow<T, Op>(
    engine_any: &mut dyn Any,
    kernel: &LightKernel,
    reads: &[TensorRead<'_>],
) -> tenferro_runtime::Result<Option<Tensor>>
where
    T: LightReadScalar + IntegerPowElem,
    Op: BinaryOpTag<T>,
{
    exec_binary_zip_with_preflight::<T, Op>(
        engine_any,
        kernel,
        reads,
        |rhs_view, _, rhs_is_scalar, exec| {
            // Match `typed_integer_pow_view_with_pool`: a negative rank-0 scalar
            // exponent is refused even when the output is empty.
            let has_neg = if rhs_is_scalar {
                let off = rhs_view.offset();
                off >= 0
                    && (off as usize) < rhs_view.data().len()
                    && rhs_view.data()[off as usize].is_negative_exponent()
            } else if rhs_view.is_empty() {
                false
            } else {
                strided_kernel::reduce(
                    rhs_view,
                    |v| v.is_negative_exponent(),
                    |a, b| a || b,
                    false,
                    exec,
                )
                .map_err(|err| crate::Error::backend_source(OP, err))?
            };
            if has_neg {
                return Err(crate::cpu_negative_integer_exponent("pow", T::dtype()).into());
            }
            Ok(())
        },
    )
}

fn exec_binary_zip_with_preflight<T, Op>(
    engine_any: &mut dyn Any,
    kernel: &LightKernel,
    reads: &[TensorRead<'_>],
    preflight_rhs: impl FnOnce(
        &StridedView<'_, T>,
        PrimitiveOpKind,
        bool,
        Exec<'_>,
    ) -> tenferro_runtime::Result<()>,
) -> tenferro_runtime::Result<Option<Tensor>>
where
    T: LightReadScalar,
    Op: BinaryOpTag<T>,
{
    let Some(engine) = downcast_cpu_engine(engine_any) else {
        return Ok(None);
    };
    debug_assert!(!engine.broken, "light kernel entered on broken CpuEngine");
    if engine.thread_budget().get() != kernel.thread_budget {
        return Ok(None);
    }
    let Some(plan) = kernel
        .plan
        .as_deref()
        .and_then(|p| p.downcast_ref::<ElementwisePlan>())
    else {
        return Ok(None);
    };
    debug_assert_capability_and_injectivity(plan.op_kind, plan.dtype, kernel);

    let (lhs_slice, lhs_base) = read_host_slice_and_offset::<T>(&reads[0])?;
    let (rhs_slice, rhs_base) = read_host_slice_and_offset::<T>(&reads[1])?;
    let lhs_off = check_input_span(&kernel.inputs[0], lhs_slice.len(), lhs_base)?;
    let rhs_off = check_input_span(&kernel.inputs[1], rhs_slice.len(), rhs_base)?;

    let (exec_bundle, buffers, _, _) = engine.parts();
    let mut exec = exec_bundle.into_token();
    // Run any integer preflight check (zero divisor / negative exponent) before allocating.
    {
        // SAFETY: `check_input_span` proved all reachable offsets stay in bounds.
        let rhs_view = unsafe {
            StridedView::new_unchecked(
                rhs_slice,
                &kernel.inputs[1].dims,
                &kernel.inputs[1].strides,
                rhs_off,
            )
        };
        preflight_rhs(&rhs_view, plan.op_kind, plan.rhs_is_scalar, exec.reborrow())?;
    }

    // SAFETY: output metadata was validated once at build time.
    let mut exec = exec;
    let mut out = unsafe {
        PooledUninitOutput::<T>::new_prevalidated(
            buffers,
            kernel.output_dims.clone(),
            kernel.output_strides.clone(),
            kernel.output_len,
            kernel.output_byte_len,
        )?
    };
    out.touch_fresh_pages(&mut exec);
    if kernel.output_len > 0 {
        let is_par = parallel_width(&exec, KernelClass::Map, kernel.output_len).get() > 1;
        if plan.contiguous && plan.op_kind == PrimitiveOpKind::Xlogy && simd_math::has_xlogy::<T>()
        {
            let l_start = lhs_off as usize;
            let r_start = rhs_off as usize;
            let l_flat = &lhs_slice[l_start..l_start + kernel.output_len];
            let r_flat = &rhs_slice[r_start..r_start + kernel.output_len];
            let d_flat = out.as_uninit_slice_mut();
            crate::parallel::run_chunks2(
                d_flat,
                l_flat,
                r_flat,
                2048_usize.min(kernel.output_len),
                |dst, a, b| {
                    let applied = simd_math::apply_xlogy(a, b, dst);
                    debug_assert!(applied, "xlogy SIMD kernel declined equal-length chunk");
                },
                exec,
            );
        } else if plan.contiguous && !is_par {
            let l_start = lhs_off as usize;
            let r_start = rhs_off as usize;
            let l_flat = &lhs_slice[l_start..l_start + kernel.output_len];
            let r_flat = &rhs_slice[r_start..r_start + kernel.output_len];
            let d_flat = out.as_uninit_slice_mut();
            for ((dst, &l), &r) in d_flat.iter_mut().zip(l_flat.iter()).zip(r_flat.iter()) {
                dst.write(Op::apply(l, r));
            }
        } else {
            // SAFETY: input spans checked above; output layout proven injective at build time.
            let lhs_view: StridedView<'_, T> = unsafe {
                StridedView::new_unchecked(
                    lhs_slice,
                    &kernel.inputs[0].dims,
                    &kernel.inputs[0].strides,
                    lhs_off,
                )
            };
            let rhs_view: StridedView<'_, T> = unsafe {
                StridedView::new_unchecked(
                    rhs_slice,
                    &kernel.inputs[1].dims,
                    &kernel.inputs[1].strides,
                    rhs_off,
                )
            };
            let mut dst_view = unsafe { out.as_uninit_view_mut_unchecked() };
            unsafe {
                zip_map2_into_validated(
                    &mut dst_view,
                    &lhs_view,
                    &rhs_view,
                    |l, r| MaybeUninit::new(Op::apply(l, r)),
                    plan.validated,
                    exec,
                )
            }
            .map_err(|err| crate::Error::backend_source(OP, err))?;
        }
    }
    // SAFETY: every logical element of `out` has been initialized above.
    let typed = unsafe { out.assume_init_recycled()? };
    Ok(Some(T::typed_tensor_into_tensor(typed)))
}

// ============================================================================
// 4. Materializing Structural Light Kernels (Transpose, Reshape, BroadcastInDim)
// ============================================================================

fn select_structural_copy_fn(dtype: DType) -> Option<LightKernelFn> {
    match dtype {
        #[cfg(feature = "dtype-f32")]
        DType::F32 => Some(exec_structural_copy::<f32>),
        #[cfg(feature = "dtype-f64")]
        DType::F64 => Some(exec_structural_copy::<f64>),
        #[cfg(feature = "dtype-i32")]
        DType::I32 => Some(exec_structural_copy::<i32>),
        #[cfg(feature = "dtype-i64")]
        DType::I64 => Some(exec_structural_copy::<i64>),
        #[cfg(feature = "dtype-bool")]
        DType::Bool => Some(exec_structural_copy::<bool>),
        #[cfg(feature = "dtype-c32")]
        DType::C32 => Some(exec_structural_copy::<Complex32>),
        #[cfg(feature = "dtype-c64")]
        DType::C64 => Some(exec_structural_copy::<Complex64>),
        _ => None,
    }
}

fn prepare_transpose(
    request: &LightKernelRequest<'_>,
    thread_budget: usize,
) -> Option<LightKernel> {
    if request.inputs.len() != 1 || request.input_dtypes.len() != 1 {
        return None;
    }
    let dtype = request.input_dtypes[0];
    if request.output_dtype != dtype {
        return None;
    }
    let perm = request.perm?;
    let inp = &request.inputs[0];
    let rank = inp.dims.len();
    if perm.len() != rank {
        return None;
    }
    let mut seen = vec![false; rank];
    let mut permuted_dims = ShapeVec::with_capacity(rank);
    let mut permuted_strides = StrideVec::with_capacity(rank);
    for &axis in perm {
        if axis >= rank || seen[axis] {
            return None;
        }
        seen[axis] = true;
        permuted_dims.push(inp.dims[axis]);
        permuted_strides.push(inp.strides[axis]);
    }
    if permuted_dims != request.output.dims {
        return None;
    }
    let len = checked_shape_product(OP, "output", &request.output.dims).ok()?;
    let byte_len = output_byte_len(dtype, len)?;
    let input_spec = build_input_spec(inp)?;
    tenferro_cpu_basic::count_injectivity_validation();
    let copy_plan = CopyPlan::compile(
        &request.output.dims,
        &request.output.strides,
        &permuted_strides,
    )
    .ok()?;
    let call = select_structural_copy_fn(dtype)?;
    let plan = StructuralCopyPlan {
        plan: copy_plan,
        copy_dims: request.output.dims.clone(),
        copy_dst_strides: request.output.strides.clone(),
        copy_src_strides: permuted_strides,
    };
    let mut inputs = TinyVec::new();
    inputs.push(input_spec);
    Some(LightKernel {
        call,
        output_dims: request.output.dims.clone(),
        output_strides: request.output.strides.clone(),
        output_len: len,
        output_byte_len: byte_len,
        output_placement: request.output_placement.clone(),
        inputs,
        thread_budget,
        plan_heap_bytes: plan.heap_bytes(),
        plan: Some(Arc::new(plan)),
    })
}

fn prepare_reshape(request: &LightKernelRequest<'_>, thread_budget: usize) -> Option<LightKernel> {
    if request.inputs.len() != 1 || request.input_dtypes.len() != 1 {
        return None;
    }
    let dtype = request.input_dtypes[0];
    if request.output_dtype != dtype {
        return None;
    }
    let inp = &request.inputs[0];
    let old_n = checked_shape_product(OP, "input", &inp.dims).ok()?;
    let new_n = checked_shape_product(OP, "output", &request.output.dims).ok()?;
    if old_n != new_n {
        return None;
    }
    let byte_len = output_byte_len(dtype, new_n)?;
    let input_spec = build_input_spec(inp)?;
    let copy_dst_strides: StrideVec = strided_kernel::col_major_strides(&inp.dims)
        .as_slice()
        .iter()
        .copied()
        .collect();
    tenferro_cpu_basic::count_injectivity_validation();
    let copy_plan = CopyPlan::compile(&inp.dims, &copy_dst_strides, &inp.strides).ok()?;
    let call = select_structural_copy_fn(dtype)?;
    let plan = StructuralCopyPlan {
        plan: copy_plan,
        copy_dims: inp.dims.clone(),
        copy_dst_strides,
        copy_src_strides: inp.strides.clone(),
    };
    let mut inputs = TinyVec::new();
    inputs.push(input_spec);
    Some(LightKernel {
        call,
        output_dims: request.output.dims.clone(),
        output_strides: request.output.strides.clone(),
        output_len: new_n,
        output_byte_len: byte_len,
        output_placement: request.output_placement.clone(),
        inputs,
        thread_budget,
        plan_heap_bytes: plan.heap_bytes(),
        plan: Some(Arc::new(plan)),
    })
}

fn exec_structural_copy<T: LightReadScalar>(
    engine_any: &mut dyn Any,
    kernel: &LightKernel,
    reads: &[TensorRead<'_>],
) -> tenferro_runtime::Result<Option<Tensor>> {
    let Some(engine) = downcast_cpu_engine(engine_any) else {
        return Ok(None);
    };
    debug_assert!(!engine.broken, "light kernel entered on broken CpuEngine");
    if engine.thread_budget().get() != kernel.thread_budget {
        return Ok(None);
    }
    let Some(plan) = kernel
        .plan
        .as_deref()
        .and_then(|p| p.downcast_ref::<StructuralCopyPlan>())
    else {
        return Ok(None);
    };
    debug_assert_injectivity(kernel);

    let (src_slice, base_offset) = read_host_slice_and_offset::<T>(&reads[0])?;
    let eff_offset = check_input_span(&kernel.inputs[0], src_slice.len(), base_offset)?;

    let (exec_bundle, buffers, _, _) = engine.parts();
    let exec = exec_bundle.into_token();
    // SAFETY: output metadata was validated once at build time.
    let mut exec = exec;
    let mut out = unsafe {
        PooledUninitOutput::<T>::new_prevalidated(
            buffers,
            kernel.output_dims.clone(),
            kernel.output_strides.clone(),
            kernel.output_len,
            kernel.output_byte_len,
        )?
    };
    out.touch_fresh_pages(&mut exec);
    if kernel.output_len > 0 {
        // SAFETY: `check_input_span` proved `src` offsets are in bounds and
        // `CopyPlan::compile` validated the exact layout pair and destination
        // injectivity.
        let src = unsafe {
            RawStridedRef::new_unchecked(
                src_slice,
                &plan.copy_dims,
                &plan.copy_src_strides,
                eff_offset,
            )
        };
        let mut dst = unsafe {
            RawStridedMut::new_unchecked(
                out.as_uninit_slice_mut(),
                &plan.copy_dims,
                &plan.copy_dst_strides,
                0,
            )
        };
        plan.plan
            .execute_uninit(&mut dst, &src, exec)
            .map_err(|err| crate::Error::backend_source(OP, err))?;
    }
    // SAFETY: every logical element of `out` has been initialized above.
    let mut typed = unsafe { out.assume_init_recycled()? };
    if kernel.output_placement != Placement::default() {
        typed.set_placement(kernel.output_placement.clone())?;
    }
    Ok(Some(T::typed_tensor_into_tensor(typed)))
}

fn prepare_broadcast(
    request: &LightKernelRequest<'_>,
    thread_budget: usize,
) -> Option<LightKernel> {
    if request.inputs.len() != 1 || request.input_dtypes.len() != 1 {
        return None;
    }
    let dtype = request.input_dtypes[0];
    if request.output_dtype != dtype {
        return None;
    }
    let bdims = request.broadcast_dims?;
    let inp = &request.inputs[0];
    let src_rank = inp.dims.len();
    let dst_rank = request.output.dims.len();
    if bdims.len() != src_rank {
        return None;
    }
    let mut seen = vec![false; dst_rank];
    let mut broadcast_strides = StrideVec::new();
    broadcast_strides.resize(dst_rank, 0isize);
    for (src_ax, &dst_ax) in bdims.iter().enumerate() {
        if dst_ax >= dst_rank || seen[dst_ax] {
            return None;
        }
        seen[dst_ax] = true;
        let src_dim = inp.dims[src_ax];
        let dst_dim = request.output.dims[dst_ax];
        if src_dim == dst_dim {
            broadcast_strides[dst_ax] = if src_dim == 1 { 0 } else { inp.strides[src_ax] };
        } else if src_dim == 1 {
            broadcast_strides[dst_ax] = 0;
        } else {
            return None;
        }
    }
    let (len, byte_len, validated) = validate_output_layout(request.output, dtype)?;
    let input_spec = build_input_spec(inp)?;
    let call = select_broadcast_fn(dtype)?;
    let plan = ElementwisePlan {
        validated,
        contiguous: false,
        op_kind: PrimitiveOpKind::BroadcastInDim,
        dtype,
        rhs_is_scalar: false,
        broadcast_strides: Some(broadcast_strides),
    };
    let mut inputs = TinyVec::new();
    inputs.push(input_spec);
    Some(LightKernel {
        call,
        output_dims: request.output.dims.clone(),
        output_strides: request.output.strides.clone(),
        output_len: len,
        output_byte_len: byte_len,
        output_placement: request.output_placement.clone(),
        inputs,
        thread_budget,
        plan_heap_bytes: plan.heap_bytes(),
        plan: Some(Arc::new(plan)),
    })
}

fn select_broadcast_fn(dtype: DType) -> Option<LightKernelFn> {
    match dtype {
        #[cfg(feature = "dtype-f32")]
        DType::F32 => Some(exec_light_broadcast::<f32>),
        #[cfg(feature = "dtype-f64")]
        DType::F64 => Some(exec_light_broadcast::<f64>),
        #[cfg(feature = "dtype-i32")]
        DType::I32 => Some(exec_light_broadcast::<i32>),
        #[cfg(feature = "dtype-i64")]
        DType::I64 => Some(exec_light_broadcast::<i64>),
        #[cfg(feature = "dtype-bool")]
        DType::Bool => Some(exec_light_broadcast::<bool>),
        #[cfg(feature = "dtype-c32")]
        DType::C32 => Some(exec_light_broadcast::<Complex32>),
        #[cfg(feature = "dtype-c64")]
        DType::C64 => Some(exec_light_broadcast::<Complex64>),
        _ => None,
    }
}

fn exec_light_broadcast<T: LightReadScalar>(
    engine_any: &mut dyn Any,
    kernel: &LightKernel,
    reads: &[TensorRead<'_>],
) -> tenferro_runtime::Result<Option<Tensor>> {
    let Some(engine) = downcast_cpu_engine(engine_any) else {
        return Ok(None);
    };
    debug_assert!(!engine.broken, "light kernel entered on broken CpuEngine");
    if engine.thread_budget().get() != kernel.thread_budget {
        return Ok(None);
    }
    let Some(plan) = kernel
        .plan
        .as_deref()
        .and_then(|p| p.downcast_ref::<ElementwisePlan>())
    else {
        return Ok(None);
    };
    let Some(broadcast_strides) = plan.broadcast_strides.as_ref() else {
        return Ok(None);
    };
    debug_assert_injectivity(kernel);

    let (src_slice, base_offset) = read_host_slice_and_offset::<T>(&reads[0])?;
    let eff_offset = check_input_span(&kernel.inputs[0], src_slice.len(), base_offset)?;

    let (exec_bundle, buffers, _, _) = engine.parts();
    let exec = exec_bundle.into_token();
    // SAFETY: output metadata was validated once at build time.
    let mut exec = exec;
    let mut out = unsafe {
        PooledUninitOutput::<T>::new_prevalidated(
            buffers,
            kernel.output_dims.clone(),
            kernel.output_strides.clone(),
            kernel.output_len,
            kernel.output_byte_len,
        )?
    };
    out.touch_fresh_pages(&mut exec);
    if kernel.output_len > 0 {
        // SAFETY: `check_input_span` proved all reachable offsets stay in bounds
        // (broadcast axes have stride 0 so they never expand the reachable set).
        let src_view: StridedView<'_, T> = unsafe {
            StridedView::new_unchecked(
                src_slice,
                &kernel.output_dims,
                broadcast_strides,
                eff_offset,
            )
        };
        let mut dst_view: StridedViewMut<'_, MaybeUninit<T>> =
            unsafe { out.as_uninit_view_mut_unchecked() };
        unsafe {
            map_into_validated(
                &mut dst_view,
                &src_view,
                MaybeUninit::new,
                plan.validated,
                exec,
            )
        }
        .map_err(|err| crate::Error::backend_source(OP, err))?;
    }
    // SAFETY: every logical element of `out` has been initialized above.
    let mut typed = unsafe { out.assume_init_recycled()? };
    if kernel.output_placement != Placement::default() {
        typed.set_placement(kernel.output_placement.clone())?;
    }
    Ok(Some(T::typed_tensor_into_tensor(typed)))
}

#[cfg(test)]
mod tests {
    use std::mem::size_of;

    use tenferro_core_ops::PrimitiveOpKind;
    use tenferro_runtime::{LightKernelLayout, LightKernelRequest};
    use tenferro_tensor::{DType, Placement, ShapeVec, StrideVec};

    use super::prepare_cpu_light_kernel;
    use crate::CpuEngine;

    #[test]
    fn high_rank_structural_copy_plan_reports_heap_bytes() {
        // Rank 10 exceeds `ShapeVec`/`StrideVec`'s inline capacity (8), so
        // `StructuralCopyPlan`'s `copy_dims`, `copy_dst_strides`, and
        // `copy_src_strides` all spill to the heap.
        const RANK: usize = 10;
        let dims: ShapeVec = [1usize; RANK].into_iter().collect();
        let strides: StrideVec = [1isize; RANK].into_iter().collect();
        assert!(dims.is_heap());
        assert!(strides.is_heap());
        let perm: [usize; RANK] = [9, 8, 7, 6, 5, 4, 3, 2, 1, 0];
        let input = LightKernelLayout {
            dims: dims.clone(),
            strides: strides.clone(),
            offset_delta: 0,
        };
        let output = LightKernelLayout {
            dims,
            strides,
            offset_delta: 0,
        };
        let request = LightKernelRequest {
            op: PrimitiveOpKind::Transpose,
            inputs: &[input],
            input_dtypes: &[DType::F64],
            output: &output,
            output_dtype: DType::F64,
            output_placement: &Placement::default(),
            perm: Some(&perm),
            broadcast_dims: None,
        };
        let engine = CpuEngine::serial();
        let kernel = prepare_cpu_light_kernel(&engine, &request).expect("transpose light kernel");
        let expected_heap = RANK * size_of::<usize>() + 2 * RANK * size_of::<isize>();
        assert_eq!(kernel.plan_heap_bytes, expected_heap);
    }
}
