#![doc(hidden)]
// A reduced build compiles dispatch arms out, which leaves helpers and imports that only those arms
// used; they are live in the default (`full`) build, where this lint stays on.
#![cfg_attr(
    not(feature = "full"),
    allow(unused_imports, unused_variables, unused_mut, dead_code)
)]

//! Fused CPU elementwise execution.
//!
//! # Cargo features
//!
//! `dtype-f64`, `dtype-f32`, `dtype-c64`, `dtype-c32`, `dtype-i32`, `dtype-i64` and `dtype-bool`
//! compile the kernels of that dtype in or out (`dtype-c64` turns on `dtype-f64`, `dtype-c32`
//! turns on `dtype-f32`). `full` is their union and the default. They are forwarded from
//! `tenferro-cpu`, whose `# Cargo features` section is the reference; a compiled-out kernel
//! returns `Error::Unsupported` naming the feature. No feature touches the CPU instruction set.

/// Internal result alias for the fused CPU adapter.
///
/// # Examples
///
/// ```rust
/// use tenferro_cpu_fused::Result;
/// let result: Result<()> = Ok(());
/// assert!(result.is_ok());
/// ```
pub type Result<T> = tenferro_tensor::Result<T>;
pub use tenferro_tensor::{DType, Error, Tensor, TypedTensor};

use std::mem::size_of_val;
use strided_basic::{ErasedRawStridedPtr, ErasedRawStridedRef, Exec, KernelDType};
use strided_fused::{ErasedFusedPlan, FusedInst, FusedOp, FusedPlan};
use tenferro_cpu_basic::{
    erased_raw_strided_ref, erased_raw_strided_uninit_mut, typed_host_data, BufferPool, PoolScalar,
    PooledUninitOutput,
};
use tenferro_tensor::backend::{
    ElementwiseFusionInputView, ElementwiseFusionOp, ElementwiseFusionPlan,
};
use tenferro_tensor::col_major_strides;
use tenferro_tensor::{ShapeVec, StrideVec};

const ELEMENTWISE_FUSION_OP: &str = "execute_elementwise_fusion";

const ELEMENTWISE_FUSION_MIN_ELEMENTS: usize = 16 * 1024;

/// Largest input count `strided_fused::ErasedFusedPlan` accepts.
///
/// [`elementwise_fusion_with_pool`] declines larger plans, and the CPU runtime
/// engine reports this limit so the prepared planner does not plan such
/// regions at all.
///
/// # Examples
///
/// ```rust
/// assert_eq!(tenferro_cpu_fused::ERASED_FUSION_MAX_INPUTS, 4);
/// ```
pub const ERASED_FUSION_MAX_INPUTS: usize = 4;

fn validate_elementwise_fusion_inputs(
    inputs: &[&Tensor],
    plan: &ElementwiseFusionPlan,
) -> crate::Result<bool> {
    if inputs.len() != plan.input_count() {
        return Err(crate::Error::invalid_argument(
            ELEMENTWISE_FUSION_OP,
            "inputs",
            format!(
                "plan expects {} inputs but backend received {}",
                plan.input_count(),
                inputs.len()
            ),
        ));
    }
    if plan.outputs().is_empty() {
        return Ok(false);
    }
    for input in inputs {
        if input.dtype() != plan.dtype() {
            return Err(tenferro_cpu_basic::dtype_mismatch_or_disabled(
                ELEMENTWISE_FUSION_OP,
                input.dtype(),
                plan.dtype(),
            ));
        }
    }
    Ok(true)
}

fn strided_fused_op(op: ElementwiseFusionOp) -> FusedOp {
    match op {
        ElementwiseFusionOp::Add => FusedOp::Add,
        // `FusedOp::Subtract` is the scalar type's own `-`: IEEE for
        // `f32`/`f64`, so it matches the unfused binary kernel bit for bit,
        // including which NaN payload and sign propagate (#2757).
        ElementwiseFusionOp::Subtract => FusedOp::Subtract,
        ElementwiseFusionOp::Multiply => FusedOp::Multiply,
        ElementwiseFusionOp::Negate => FusedOp::Negate,
        ElementwiseFusionOp::Conj => FusedOp::Conj,
        ElementwiseFusionOp::Divide => FusedOp::Divide,
        ElementwiseFusionOp::Abs => FusedOp::Abs,
        ElementwiseFusionOp::Exp => FusedOp::Exp,
        ElementwiseFusionOp::Log => FusedOp::Log,
        ElementwiseFusionOp::Sin => FusedOp::Sin,
        ElementwiseFusionOp::Cos => FusedOp::Cos,
        ElementwiseFusionOp::Tanh => FusedOp::Tanh,
        ElementwiseFusionOp::Sqrt => FusedOp::Sqrt,
        ElementwiseFusionOp::Rsqrt => FusedOp::Rsqrt,
        ElementwiseFusionOp::Pow => FusedOp::Pow,
        ElementwiseFusionOp::Expm1 => FusedOp::Expm1,
        ElementwiseFusionOp::Log1p => FusedOp::Log1p,
        // `strided-fused 0.6.0` propagates NaN through the ordered selects; the
        // unfused kernels use the same `strided_basic` functions.
        ElementwiseFusionOp::Maximum => FusedOp::Maximum,
        ElementwiseFusionOp::Minimum => FusedOp::Minimum,
        ElementwiseFusionOp::Clamp => FusedOp::Clamp,
        // INVARIANT: `plan_uses_unfused_op` declines remainder/`erf`/`erfc`/`xlogy` and the
        // activations (which have no `strided_fused` instruction) before a strided plan is
        // built.
        ElementwiseFusionOp::Remainder
        | ElementwiseFusionOp::Erf
        | ElementwiseFusionOp::Erfc
        | ElementwiseFusionOp::Xlogy
        | ElementwiseFusionOp::Sigmoid
        | ElementwiseFusionOp::Silu
        | ElementwiseFusionOp::Softplus
        | ElementwiseFusionOp::Gelu
        | ElementwiseFusionOp::GeluTanh => {
            unreachable!(
                "ops without a selected strided_fused instruction are declined before CPU fusion"
            )
        }
    }
}

/// Whether the plan contains an op that `strided_fused` cannot replay.
///
/// `erf`, `erfc`, `xlogy` and the five activations have no `FusedOp`
/// instruction yet, so a region containing them is declined and its ops run
/// unfused; an activation then runs its own one-pass `elem-simd-math` kernel
/// (`docs/design/nn-ops-speed.md` §3.1, item 5).
fn plan_uses_unfused_op(plan: &ElementwiseFusionPlan) -> bool {
    plan.ops().iter().any(|inst| {
        matches!(
            inst.op(),
            ElementwiseFusionOp::Remainder
                | ElementwiseFusionOp::Erf
                | ElementwiseFusionOp::Erfc
                | ElementwiseFusionOp::Xlogy
                | ElementwiseFusionOp::Sigmoid
                | ElementwiseFusionOp::Silu
                | ElementwiseFusionOp::Softplus
                | ElementwiseFusionOp::Gelu
                | ElementwiseFusionOp::GeluTanh
        )
    })
}

fn should_defer_to_broadcast_multiply_special_case(plan: &ElementwiseFusionPlan) -> bool {
    !plan.input_views().iter().all(|view| view.is_identity())
        && plan.ops().len() == 1
        && plan.outputs() == [plan.input_count()]
        && plan.ops()[0].op() == ElementwiseFusionOp::Multiply
}

fn strided_fused_plan(plan: &ElementwiseFusionPlan) -> FusedPlan {
    FusedPlan::new(
        plan.input_count(),
        plan.outputs().iter().copied(),
        plan.ops()
            .iter()
            .map(|inst| FusedInst::new(strided_fused_op(inst.op()), inst.inputs().iter().copied())),
    )
}

/// The two dtypes the CPU fused replay covers.
#[derive(Clone, Copy)]
enum FusedDType {
    #[cfg(feature = "dtype-f32")]
    F32,
    #[cfg(feature = "dtype-f64")]
    F64,
}

impl FusedDType {
    /// The erased kernel tag for this dtype.
    fn kernel(self) -> KernelDType {
        match self {
            #[cfg(feature = "dtype-f32")]
            FusedDType::F32 => KernelDType::F32,
            #[cfg(feature = "dtype-f64")]
            FusedDType::F64 => KernelDType::F64,
        }
    }
}

/// The fused dtype a plan selects, or `None` when the region stays unfused.
///
/// Only `F32`/`F64` are selected: `strided-fused 0.6.0`'s vectorized chunk
/// replay covers only those dtypes, and every other preset dtype would run the
/// unmeasured per-element interpreter. Ordered ops (`Maximum`/`Minimum`/
/// `Clamp`) are selected: `strided-fused 0.6.0` propagates NaN through them
/// with the same `strided_basic` select the unfused kernels use, so the fused
/// route matches the per-instruction route bit for bit (`R-numerics-01`,
/// strided-rs#315).
fn select_fused_dtype(plan: &ElementwiseFusionPlan) -> Option<FusedDType> {
    match plan.dtype() {
        #[cfg(feature = "dtype-f32")]
        DType::F32 => Some(FusedDType::F32),
        #[cfg(feature = "dtype-f64")]
        DType::F64 => Some(FusedDType::F64),
        _ => None,
    }
}

fn typed_bytes<T>(data: &[T]) -> &[u8] {
    // SAFETY: `data` is an aligned typed slice. The returned byte slice has
    // the same lifetime and exact byte length, and is read-only.
    unsafe { std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), size_of_val(data)) }
}

struct ErasedFusionInput<'a> {
    data: &'a [u8],
    dims: ShapeVec,
    strides: StrideVec,
}

fn tensor_host_bytes(dtype: FusedDType, input: &Tensor) -> crate::Result<&[u8]> {
    let op = ELEMENTWISE_FUSION_OP;
    macro_rules! bytes {
        ($tensor:expr) => {
            typed_host_data(op, $tensor).map(typed_bytes)
        };
    }

    match dtype {
        #[cfg(feature = "dtype-f32")]
        FusedDType::F32 => bytes!(fused_host::<f32>(op, input)?),
        #[cfg(feature = "dtype-f64")]
        FusedDType::F64 => bytes!(fused_host::<f64>(op, input)?),
    }
}
/// The typed tensor behind `input`, or the refusal this path produces for one.
///
/// Callers select `T` from the plan's fused dtype, so `None` means the tensor's
/// runtime dtype disagrees with that selection rather than a caller mistake.
fn fused_host<'a, T: tenferro_tensor::TensorScalar>(
    op: &'static str,
    input: &'a Tensor,
) -> crate::Result<&'a TypedTensor<T>> {
    input.as_typed::<T>().ok_or_else(|| {
        tenferro_cpu_basic::unsupported_dtype_or_disabled(
            op,
            input.dtype(),
            "an externally defined payload is not a fused input",
        )
    })
}

fn erased_fusion_input<'a>(
    dtype: FusedDType,
    input: &'a Tensor,
    view: &ElementwiseFusionInputView,
) -> crate::Result<ErasedFusionInput<'a>> {
    let data = tensor_host_bytes(dtype, input)?;
    let base_shape = input.shape();
    let base_strides = col_major_strides(base_shape)?;
    let ElementwiseFusionInputView::BroadcastInDim { shape, dims } = view else {
        return Ok(ErasedFusionInput {
            data,
            dims: ShapeVec::from(base_shape),
            strides: base_strides,
        });
    };

    if dims.len() != base_shape.len() {
        return Err(crate::Error::invalid_argument(
            ELEMENTWISE_FUSION_OP,
            "configuration",
            format!(
                "broadcast dims length {} does not match input rank {}",
                dims.len(),
                base_shape.len()
            ),
        ));
    }

    let mut strides: StrideVec = std::iter::repeat_n(0isize, shape.len()).collect();
    let mut seen = vec![false; shape.len()];
    for (source_axis, &target_axis) in dims.iter().enumerate() {
        if target_axis >= shape.len() {
            return Err(crate::Error::axis_out_of_bounds(
                ELEMENTWISE_FUSION_OP,
                target_axis,
                shape.len(),
            ));
        }
        if seen[target_axis] {
            return Err(crate::Error::duplicate_axis(
                ELEMENTWISE_FUSION_OP,
                target_axis,
                "broadcast dims",
            ));
        }
        seen[target_axis] = true;
        let source_dim = base_shape[source_axis];
        let target_dim = shape[target_axis];
        if source_dim != target_dim && source_dim != 1 {
            return Err(crate::Error::shape_mismatch(
                ELEMENTWISE_FUSION_OP,
                shape.to_vec(),
                base_shape.to_vec(),
            ));
        }
        if source_dim == target_dim {
            strides[target_axis] = base_strides[source_axis];
        }
    }

    Ok(ErasedFusionInput {
        data,
        dims: ShapeVec::from(shape.as_slice()),
        strides,
    })
}

#[doc(hidden)]
pub fn elementwise_fusion_with_pool(
    buffers: &mut BufferPool,
    inputs: &[&Tensor],
    plan: &ElementwiseFusionPlan,
    exec: Exec<'_>,
) -> crate::Result<Option<Vec<Tensor>>> {
    if !validate_elementwise_fusion_inputs(inputs, plan)? {
        return Ok(None);
    }
    if inputs.is_empty() || inputs.len() > ERASED_FUSION_MAX_INPUTS {
        return Ok(None);
    }
    if plan_uses_unfused_op(plan) {
        return Ok(None);
    }
    if should_defer_to_broadcast_multiply_special_case(plan) {
        return Ok(None);
    }
    let Some(dtype) = select_fused_dtype(plan) else {
        return Ok(None);
    };

    let input_layouts = inputs
        .iter()
        .zip(plan.input_views())
        .map(|(input, view)| erased_fusion_input(dtype, input, view))
        .collect::<crate::Result<Vec<_>>>()?;
    let shape = input_layouts[0].dims.clone();
    if input_layouts
        .iter()
        .skip(1)
        .any(|input| input.dims != shape)
    {
        return Ok(None);
    }
    let element_count =
        tenferro_tensor::validate::checked_shape_product(ELEMENTWISE_FUSION_OP, "shape", &shape)?;
    if element_count < ELEMENTWISE_FUSION_MIN_ELEMENTS {
        return Ok(None);
    }

    let input_refs = input_layouts
        .iter()
        .map(|input| {
            // SAFETY: fusion inputs are initialized typed storage with matching
            // dtype and alignment; validated layouts bound every reachable read
            // for the retained input borrow.
            unsafe {
                erased_raw_strided_ref(dtype.kernel(), input.data, &input.dims, &input.strides, 0)
            }
            .map_err(|err| crate::Error::backend_source(ELEMENTWISE_FUSION_OP, err))
        })
        .collect::<crate::Result<Vec<_>>>()?;

    execute_erased_fused_outputs(buffers, dtype, &input_refs, &shape, plan, exec).map(Some)
}

fn execute_erased_fused_outputs(
    buffers: &mut BufferPool,
    dtype: FusedDType,
    input_refs: &[ErasedRawStridedRef<'_>],
    shape: &[usize],
    plan: &ElementwiseFusionPlan,
    exec: Exec<'_>,
) -> crate::Result<Vec<Tensor>> {
    let input_ptrs: Vec<_> = input_refs
        .iter()
        .map(ErasedRawStridedPtr::from_ref)
        .collect();
    let kernel = dtype.kernel();
    match dtype {
        #[cfg(feature = "dtype-f32")]
        FusedDType::F32 => {
            execute_erased_fused_plan::<f32>(buffers, kernel, &input_ptrs, shape, plan, exec)
        }
        #[cfg(feature = "dtype-f64")]
        FusedDType::F64 => {
            execute_erased_fused_plan::<f64>(buffers, kernel, &input_ptrs, shape, plan, exec)
        }
    }
}

/// Compile one strided plan for every live output and replay it once.
///
/// The plan's `outputs` are executed in order by
/// [`ErasedFusedPlan::execute_outputs_uninit`], so a region with several live
/// outputs replays its instruction list a single time instead of once per
/// output.
fn execute_erased_fused_plan<T>(
    buffers: &mut BufferPool,
    dtype: KernelDType,
    input_ptrs: &[ErasedRawStridedPtr<'_>],
    shape: &[usize],
    plan: &ElementwiseFusionPlan,
    exec: Exec<'_>,
) -> crate::Result<Vec<Tensor>>
where
    T: Clone + PoolScalar,
{
    let erased_plan = ErasedFusedPlan::compile(dtype, strided_fused_plan(plan))
        .map_err(|err| crate::Error::backend_source(ELEMENTWISE_FUSION_OP, err))?;
    let output_strides = col_major_strides(shape)?;
    let mut outputs = plan
        .outputs()
        .iter()
        .map(|_| PooledUninitOutput::<T>::new(buffers, shape))
        .collect::<crate::Result<Vec<_>>>()?;
    // SAFETY: every pooled output exclusively owns its allocation with matching
    // dtype/alignment, the destination descriptors borrow each output mutably
    // for the exclusive lifetime of `dests`, and the fused plan overwrites
    // every reachable element before `assume_init_recycled` exposes typed
    // storage.
    let mut dests = outputs
        .iter_mut()
        .map(|output| {
            // SAFETY: as above.
            unsafe {
                erased_raw_strided_uninit_mut(
                    dtype,
                    output.as_uninit_bytes_mut(),
                    shape,
                    &output_strides,
                    0,
                )
            }
            .map_err(|err| crate::Error::backend_source(ELEMENTWISE_FUSION_OP, err))
        })
        .collect::<crate::Result<Vec<_>>>()?;
    erased_plan
        .execute_outputs_uninit(&mut dests, input_ptrs, exec)
        .map_err(|err| crate::Error::backend_source(ELEMENTWISE_FUSION_OP, err))?;
    drop(dests);
    outputs
        .drain(..)
        .map(|output| {
            // SAFETY: the fused replay wrote every logical destination element
            // and retains no destination view.
            let tensor = unsafe { output.assume_init_recycled()? };
            Ok(Tensor::from_typed::<T>(tensor))
        })
        .collect()
}

#[cfg(test)]
mod tests;
