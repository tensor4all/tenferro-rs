use crate::buffer_pool::{BufferPool, PoolScalar};
use crate::engine::guard_unwind;
use crate::{CpuEngine, CpuPlanCache, Tensor, TensorRead, TensorValue, TensorWrite};
use num_complex::{Complex32, Complex64};
use tenferro_core_ops::RngAlgorithm;
use tenferro_tensor::backend::{ElementwiseFusionPlan, Engine};
use tenferro_tensor::{
    ActivationOp, CompareDir, ContractionScalar, DType, DotGeneralConfig, ElementwiseReadOp,
    GatherConfig, PadConfig, ScatterConfig, SliceConfig, TensorView, TypedTensor,
};
use tenferro_tensor::{
    DotGeneralAccumulation, SessionCachedDot, TensorAnalytic, TensorBuffer, TensorDeviceTransfer,
    TensorDot, TensorElementwise, TensorFusion, TensorIndexing, TensorRandom, TensorReduction,
    TensorStructural,
};

use super::activation;
use super::backend::elementwise_read_into_fallback_with_pool;
#[cfg(feature = "nn")]
use super::softmax;
use super::{
    analytic, copy_tensor_read_into, elementwise, indexing, materialize_tensor_read_in_domain,
    reduction, structural,
};

/// Native-engine marker for [`CpuEngine`]; private to this crate so no other
/// crate can create a token that claims to be a CPU engine.
pub(super) struct CpuEngineMarker;

/// Route an eager `dot_general` request to a slot of the engine's plan cache.
///
/// A prepared program keys a contraction plan by its instruction index, because
/// a compiled program has exactly one such index per operation. An eager call
/// has none, so this derives one from the request's geometry: the dtype, the two
/// operand shapes, the four axis lists and the conjugation flags, all of which
/// the plan key already names.
///
/// The slot only *routes*. [`crate::contraction::BinaryCache`] still compares the
/// full key - including both operand layouts, which this fingerprint deliberately
/// leaves out because reading them here would cost the very allocation the cache
/// is meant to avoid - before reusing a plan, so two requests that collide
/// rebuild instead of sharing a plan that does not apply. A collision therefore
/// costs a miss, never a wrong answer.
fn eager_dot_cache_slot(
    capacity: usize,
    lhs: &TensorRead<'_>,
    rhs: &TensorRead<'_>,
    config: &DotGeneralConfig,
    lhs_conj: bool,
    rhs_conj: bool,
) -> Option<usize> {
    use std::hash::{Hash, Hasher};

    if capacity == 0 {
        return None;
    }
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    lhs.dtype().hash(&mut hasher);
    lhs.shape().hash(&mut hasher);
    rhs.shape().hash(&mut hasher);
    config.lhs_contracting_dims.hash(&mut hasher);
    config.rhs_contracting_dims.hash(&mut hasher);
    config.lhs_batch_dims.hash(&mut hasher);
    config.rhs_batch_dims.hash(&mut hasher);
    lhs_conj.hash(&mut hasher);
    rhs_conj.hash(&mut hasher);
    Some(hasher.finish() as usize % capacity)
}

fn pooled_zero_tensor<T>(
    buffers: &mut BufferPool,
    shape: impl tenferro_tensor::IntoShapeVec,
) -> crate::Result<TypedTensor<T>>
where
    T: PoolScalar + Clone + 'static,
{
    let shape = shape.into_shape_vec();
    tenferro_tensor::validate::checked_shape_product("dot_general", "output", &shape)?;
    let mut output = crate::PooledUninitOutput::<T>::new(buffers, shape)?;
    output
        .as_uninit_slice_mut()
        .fill(std::mem::MaybeUninit::new(T::pool_zero()));
    // SAFETY: the fill above writes a valid zero value to every destination
    // element, and the output view is not retained.
    unsafe { output.assume_init_recycled() }
}

fn allocate_dot_output(
    buffers: &mut BufferPool,
    dtype: DType,
    shape: impl tenferro_tensor::IntoShapeVec,
) -> crate::Result<Tensor> {
    let shape = shape.into_shape_vec();
    match dtype {
        #[cfg(feature = "dtype-f32")]
        DType::F32 => pooled_zero_tensor(buffers, &shape).map(Tensor::from_typed::<f32>),
        #[cfg(feature = "dtype-f64")]
        DType::F64 => pooled_zero_tensor(buffers, &shape).map(Tensor::from_typed::<f64>),
        #[cfg(feature = "dtype-c32")]
        DType::C32 => pooled_zero_tensor(buffers, &shape)
            .map(Tensor::from_typed::<tenferro_tensor::Complex32>),
        #[cfg(feature = "dtype-c64")]
        DType::C64 => pooled_zero_tensor(buffers, &shape)
            .map(Tensor::from_typed::<tenferro_tensor::Complex64>),
        dtype => Err(tenferro_cpu_basic::unsupported_dtype_or_disabled(
            "dot_general",
            dtype,
            crate::cpu_contraction_unsupported_dtype_message(dtype),
        )),
    }
}

fn flatten_compact_read(
    input: TensorRead<'_>,
    element_count: usize,
) -> crate::Result<TensorRead<'_>> {
    macro_rules! flatten {
        ($variant:ident, $view:expr) => {
            Ok(TensorRead::from_view(TensorView::$variant(
                $view.reshape_view(&[element_count])?,
            )))
        };
    }
    /// The typed tensor behind a read adapter's tensor, or the refusal this adapter reports.
    fn read_refusal(tensor: &Tensor) -> crate::Error {
        tenferro_cpu_basic::unsupported_dtype_or_disabled(
            "flatten_compact_read",
            tensor.dtype(),
            "an externally defined payload is not a compact runtime read",
        )
    }

    match input {
        TensorRead::Tensor(tensor) => match tensor.dtype() {
            #[cfg(feature = "dtype-f32")]
            DType::F32 => flatten!(
                F32,
                tensor
                    .as_typed::<f32>()
                    .ok_or_else(|| read_refusal(tensor))?
                    .as_view()
            ),
            #[cfg(feature = "dtype-f64")]
            DType::F64 => flatten!(
                F64,
                tensor
                    .as_typed::<f64>()
                    .ok_or_else(|| read_refusal(tensor))?
                    .as_view()
            ),
            #[cfg(feature = "dtype-i32")]
            DType::I32 => flatten!(
                I32,
                tensor
                    .as_typed::<i32>()
                    .ok_or_else(|| read_refusal(tensor))?
                    .as_view()
            ),
            #[cfg(feature = "dtype-i64")]
            DType::I64 => flatten!(
                I64,
                tensor
                    .as_typed::<i64>()
                    .ok_or_else(|| read_refusal(tensor))?
                    .as_view()
            ),
            #[cfg(feature = "dtype-bool")]
            DType::Bool => flatten!(
                Bool,
                tensor
                    .as_typed::<bool>()
                    .ok_or_else(|| read_refusal(tensor))?
                    .as_view()
            ),
            #[cfg(feature = "dtype-c32")]
            DType::C32 => flatten!(
                C32,
                tensor
                    .as_typed::<Complex32>()
                    .ok_or_else(|| read_refusal(tensor))?
                    .as_view()
            ),
            #[cfg(feature = "dtype-c64")]
            DType::C64 => flatten!(
                C64,
                tensor
                    .as_typed::<Complex64>()
                    .ok_or_else(|| read_refusal(tensor))?
                    .as_view()
            ),
            // A caller-owned payload has no compact runtime read.
            DType::External(_) => Err(read_refusal(tensor)),
            #[allow(unreachable_patterns)]
            other => Err(tenferro_cpu_basic::dtype_disabled("read_refusal", other)),
        },
        #[cfg(feature = "dtype-f32")]
        TensorRead::View(TensorView::F32(view)) => flatten!(F32, view),
        #[cfg(feature = "dtype-f64")]
        TensorRead::View(TensorView::F64(view)) => flatten!(F64, view),
        #[cfg(feature = "dtype-i32")]
        TensorRead::View(TensorView::I32(view)) => flatten!(I32, view),
        #[cfg(feature = "dtype-i64")]
        TensorRead::View(TensorView::I64(view)) => flatten!(I64, view),
        #[cfg(feature = "dtype-bool")]
        TensorRead::View(TensorView::Bool(view)) => flatten!(Bool, view),
        #[cfg(feature = "dtype-c32")]
        TensorRead::View(TensorView::C32(view)) => flatten!(C32, view),
        #[cfg(feature = "dtype-c64")]
        TensorRead::View(TensorView::C64(view)) => flatten!(C64, view),
        #[allow(unreachable_patterns)]
        TensorRead::View(other) => Err(tenferro_cpu_basic::dtype_disabled("cpu", other.dtype())),
    }
}

/// Saturating element count of a shape, for cheap pre-entry parallel gates.
#[inline]
fn shape_elements_saturating(shape: &[usize]) -> usize {
    let mut n = 1usize;
    for &d in shape {
        n = n.saturating_mul(d);
    }
    n
}

/// Saturating upper bound on the broadcasted output element count of two shapes.
#[inline]
fn broadcast_elements_upper_bound(a: &[usize], b: &[usize]) -> usize {
    if a == b {
        return shape_elements_saturating(a);
    }
    let (long, short) = if a.len() >= b.len() { (a, b) } else { (b, a) };
    let offset = long.len() - short.len();
    let mut n = 1usize;
    for &d in &long[..offset] {
        n = n.saturating_mul(d);
    }
    for (&dl, &ds) in long[offset..].iter().zip(short.iter()) {
        n = n.saturating_mul(dl.max(ds));
    }
    n
}

/// Saturating upper bound on the broadcasted output element count of three shapes.
#[inline]
fn broadcast3_elements_upper_bound(a: &[usize], b: &[usize], c: &[usize]) -> usize {
    if a == b && b == c {
        return shape_elements_saturating(a);
    }
    broadcast_elements_upper_bound(a, b)
        .max(broadcast_elements_upper_bound(a, c))
        .max(broadcast_elements_upper_bound(b, c))
}

#[inline]
const fn dtype_byte_size_upper(dtype: DType) -> usize {
    match dtype {
        DType::Bool => 1,
        DType::F32 | DType::I32 => 4,
        DType::F64 | DType::I64 | DType::C32 => 8,
        DType::C64 | DType::External(_) => 16,
    }
}

impl CpuEngine {
    /// Replace this engine's effective batch policy, returning the previous one.
    pub(crate) fn replace_batch_policy(
        &mut self,
        policy: crate::CpuBatchPolicy,
    ) -> crate::CpuBatchPolicy {
        self.set_batch_policy(policy)
    }

    /// Run an operation with the one placement token minted for it: every
    /// worker of the engine's pool, or the serial token of a serial engine.
    /// Kernels split the token and take it by value, last.
    fn run_native_with_exec<R>(
        &mut self,
        op: impl FnOnce(threadteam::Exec<'_>, &mut BufferPool) -> crate::Result<R>,
    ) -> crate::Result<R> {
        self.check_entry("CpuEngine")?;
        let (exec, buffers, _, broken) = self.parts();
        guard_unwind(buffers, broken, |buffers| op(exec.into_token(), buffers))
    }

    /// Run a native operation, bypassing team coordination (`lead` / Mutex /
    /// thread id / Condvar) whenever `may_parallel` is false (`tenferro-rs#3147`).
    #[inline]
    fn run_native_gated<R>(
        &mut self,
        may_parallel: bool,
        op: impl FnOnce(threadteam::Exec<'_>, &mut BufferPool) -> crate::Result<R>,
    ) -> crate::Result<R> {
        self.check_entry("CpuEngine")?;
        if !may_parallel {
            return guard_unwind(&mut self.buffers, &mut self.broken, |buffers| {
                op(threadteam::Exec::serial(), buffers)
            });
        }
        let (exec, buffers, _, broken) = self.parts();
        guard_unwind(buffers, broken, |buffers| op(exec.into_token(), buffers))
    }

    /// Run a native `KernelClass` operation with a pre-entry size gate so
    /// width-1 ops run with `Exec::serial()` without touching the team.
    #[inline]
    fn run_native_for_elements<R>(
        &mut self,
        class: strided_basic::execution::KernelClass,
        elements: usize,
        op: impl FnOnce(threadteam::Exec<'_>, &mut BufferPool) -> crate::Result<R>,
    ) -> crate::Result<R> {
        let may_parallel = self.resources.may_parallelize(class, elements);
        self.run_native_gated(may_parallel, op)
    }

    fn run_native_with_plans<R>(
        &mut self,
        op: impl FnOnce(threadteam::Exec<'_>, &mut BufferPool, &CpuPlanCache) -> crate::Result<R>,
    ) -> crate::Result<R> {
        self.check_entry("CpuEngine")?;
        let (exec, buffers, plans, broken) = self.parts();
        guard_unwind(buffers, broken, |buffers| {
            op(exec.into_token(), buffers, plans)
        })
    }

    #[inline]
    fn run_native_with_plans_for_elements<R>(
        &mut self,
        class: strided_basic::execution::KernelClass,
        elements: usize,
        op: impl FnOnce(threadteam::Exec<'_>, &mut BufferPool, &CpuPlanCache) -> crate::Result<R>,
    ) -> crate::Result<R> {
        self.check_entry("CpuEngine")?;
        if !self.resources.may_parallelize(class, elements) {
            let plans = &self.plans;
            return guard_unwind(&mut self.buffers, &mut self.broken, |buffers| {
                op(threadteam::Exec::serial(), buffers, plans)
            });
        }
        let (exec, buffers, plans, broken) = self.parts();
        guard_unwind(buffers, broken, |buffers| {
            op(exec.into_token(), buffers, plans)
        })
    }

    /// The compact rank-2 `f32`/`f64`/`c32`/`c64` fast path of `dot_general_read_into_accum`.
    ///
    /// `None` means the request is not one the engine's L1 table specialises (or
    /// failed its one-time validation), and the caller runs the general path.
    fn dot_rank2_l1(
        &mut self,
        lhs: &TensorRead<'_>,
        rhs: &TensorRead<'_>,
        config: &DotGeneralConfig,
        accumulation: &DotGeneralAccumulation,
        out: &mut TensorWrite<'_>,
    ) -> Option<crate::Result<()>> {
        // Cheap screen before the provider bundle is minted.
        let (TensorRead::Tensor(l), TensorRead::Tensor(_), TensorWrite::Tensor(_)) =
            (lhs, rhs, &*out)
        else {
            return None;
        };
        if !matches!(l.dtype(), DType::F64 | DType::C64 | DType::F32 | DType::C32)
            || l.shape().len() != 2
        {
            return None;
        }
        self.check_entry("dot_general").ok()?;
        let budget = self.resources.thread_budget().get();
        let has_team = self.resources.has_team();
        let batch_policy = self.batch_policy;
        let max_retained = self.buffers.max_retained_capacity_bytes();
        let resources = &self.resources;
        let plans = &self.plans;
        let l1 = &mut self.dot_l1;
        guard_unwind(&mut self.buffers, &mut self.broken, |_| {
            l1.run(
                budget,
                has_team,
                batch_policy,
                || {
                    let retention = resources.retention_guard(max_retained);
                    let exec = resources.exec(batch_policy);
                    (retention, exec)
                },
                plans,
                lhs,
                rhs,
                config,
                accumulation,
                out,
                || {
                    eager_dot_cache_slot(
                        plans.contraction_capacity(),
                        lhs,
                        rhs,
                        config,
                        accumulation.lhs_conj,
                        accumulation.rhs_conj,
                    )
                },
            )
        })
    }

    /// Run a contraction-provider call with the engine's bundle, buffers and
    /// plans; the provider splits the bundle's token itself.
    fn run_contraction<R>(
        &mut self,
        op: impl FnOnce(&mut cpueinsum::Exec<'_>, &mut BufferPool, &CpuPlanCache) -> crate::Result<R>,
    ) -> crate::Result<R> {
        self.check_entry("dot_general")?;
        let _retention = self
            .resources
            .retention_guard(self.buffers.max_retained_capacity_bytes());
        let mut exec = self.resources.exec(self.batch_policy);
        let plans = &self.plans;
        guard_unwind(&mut self.buffers, &mut self.broken, |buffers| {
            op(&mut exec, buffers, plans)
        })
    }
}

impl TensorDeviceTransfer for CpuEngine {
    fn download_to_host(&mut self, tensor: TensorRead<'_>) -> crate::Result<Tensor> {
        self.check_entry("CpuEngine::download_to_host")?;
        if tensor.backend_family().is_some() {
            return Err(crate::Error::runtime_state(
                "CpuEngine::download_to_host",
                "CPU backend received a backend buffer; download the tensor to host with its owning backend before CPU execution",
            ));
        }
        crate::preset_view("CpuEngine::download_to_host", tensor)?.duplicate()
    }

    fn upload_host_tensor(&mut self, tensor: TensorRead<'_>) -> crate::Result<Tensor> {
        self.check_entry("CpuEngine::upload_host_tensor")?;
        if tensor.backend_family().is_some() {
            return Err(crate::Error::runtime_state(
                "CpuEngine::upload_host_tensor",
                "CPU backend upload_host_tensor expects a host tensor; download backend buffers to host before CPU execution",
            ));
        }
        crate::preset_view("CpuEngine::upload_host_tensor", tensor)?.duplicate()
    }
}

/// Delegation for unary `Map`-class operations whose kernels take the
/// operation's placement token (last) and allocate their outputs from the
/// session pool, bypassing team coordination when width is guaranteed 1.
macro_rules! delegate_unary_map_with_pool {
    ($name:ident($input:ident : $ty:ty $(, $arg:ident : $arg_ty:ty)*) => $callee:path) => {
        fn $name(&mut self, $input: $ty $(, $arg: $arg_ty)*) -> crate::Result<Tensor> {
            let elements = shape_elements_saturating($input.shape());
            self.run_native_for_elements(
                strided_basic::execution::KernelClass::Map,
                elements,
                |exec, buffers| $callee(buffers, $input $(, $arg)*, exec),
            )
        }
    };
}

/// Delegation for binary `Map`-class operations with the same pre-entry width-1
/// bypass.
macro_rules! delegate_binary_map_with_pool {
    ($name:ident($lhs:ident : $lty:ty, $rhs:ident : $rty:ty $(, $arg:ident : $arg_ty:ty)*) => $callee:path) => {
        fn $name(&mut self, $lhs: $lty, $rhs: $rty $(, $arg: $arg_ty)*) -> crate::Result<Tensor> {
            let elements = broadcast_elements_upper_bound($lhs.shape(), $rhs.shape());
            self.run_native_for_elements(
                strided_basic::execution::KernelClass::Map,
                elements,
                |exec, buffers| $callee(buffers, $lhs, $rhs $(, $arg)*, exec),
            )
        }
    };
}

/// Delegation for ternary `Map`-class operations with the same pre-entry
/// width-1 bypass.
macro_rules! delegate_ternary_map_with_pool {
    ($name:ident($a:ident : $aty:ty, $b:ident : $bty:ty, $c:ident : $cty:ty) => $callee:path) => {
        fn $name(&mut self, $a: $aty, $b: $bty, $c: $cty) -> crate::Result<Tensor> {
            let elements = broadcast3_elements_upper_bound($a.shape(), $b.shape(), $c.shape());
            self.run_native_for_elements(
                strided_basic::execution::KernelClass::Map,
                elements,
                |exec, buffers| $callee(buffers, $a, $b, $c, exec),
            )
        }
    };
}

impl TensorElementwise for CpuEngine {
    // Elementwise — direct delegation within the current session scope.
    fn elementwise_read_into(
        &mut self,
        op: ElementwiseReadOp,
        inputs: &[TensorRead<'_>],
        out: TensorWrite<'_>,
    ) -> crate::Result<()> {
        let elements = shape_elements_saturating(out.shape());
        self.run_native_for_elements(
            strided_basic::execution::KernelClass::Map,
            elements,
            |exec, buffers| {
                // The one-shot fast path or the fallback consumes the token, never both.
                tenferro_internal_cpu_kernels::elementwise_read_into_with_exec(
                    op,
                    inputs,
                    out,
                    |inputs, out, exec| {
                        elementwise_read_into_fallback_with_pool(buffers, op, inputs, out, exec)
                    },
                    exec,
                )
            },
        )
    }

    fn add_read(&mut self, lhs: TensorRead<'_>, rhs: TensorRead<'_>) -> crate::Result<Tensor> {
        let elements = broadcast_elements_upper_bound(lhs.shape(), rhs.shape());
        // Two owned tensors need no view: borrow them and skip moving the reads
        // through the closure and the dispatch below (#2769 D2).
        if let (TensorRead::Tensor(l), TensorRead::Tensor(r)) = (&lhs, &rhs) {
            let (l, r): (&Tensor, &Tensor) = (l, r);
            return self.run_native_for_elements(
                strided_basic::execution::KernelClass::Map,
                elements,
                |exec, buffers| elementwise::add_with_pool(buffers, l, r, exec),
            );
        }
        self.run_native_for_elements(
            strided_basic::execution::KernelClass::Map,
            elements,
            |exec, buffers| elementwise::add_read_with_pool(buffers, lhs, rhs, exec),
        )
    }

    delegate_binary_map_with_pool!(sub_read(lhs: TensorRead<'_>, rhs: TensorRead<'_>) => elementwise::sub_read_with_pool);
    delegate_binary_map_with_pool!(mul_read(lhs: TensorRead<'_>, rhs: TensorRead<'_>) => elementwise::mul_read_with_pool);
    delegate_unary_map_with_pool!(neg_read(input: TensorRead<'_>) => elementwise::neg_read_with_pool);
    delegate_unary_map_with_pool!(conj_read(input: TensorRead<'_>) => elementwise::conj_read_with_pool);
    delegate_binary_map_with_pool!(div_read(lhs: TensorRead<'_>, rhs: TensorRead<'_>) => elementwise::div_read_with_pool);
    delegate_binary_map_with_pool!(rem_read(lhs: TensorRead<'_>, rhs: TensorRead<'_>) => elementwise::rem_read_with_pool);
    delegate_unary_map_with_pool!(abs_read(input: TensorRead<'_>) => elementwise::abs_read_with_pool);
    delegate_unary_map_with_pool!(sign_read(input: TensorRead<'_>) => elementwise::sign_read_with_pool);
    delegate_binary_map_with_pool!(maximum_read(lhs: TensorRead<'_>, rhs: TensorRead<'_>) => elementwise::maximum_read_with_pool);
    delegate_binary_map_with_pool!(minimum_read(lhs: TensorRead<'_>, rhs: TensorRead<'_>) => elementwise::minimum_read_with_pool);
    delegate_binary_map_with_pool!(compare_read(lhs: TensorRead<'_>, rhs: TensorRead<'_>, dir: &CompareDir) => elementwise::compare_read_with_pool);
    delegate_ternary_map_with_pool!(select_read(pred: TensorRead<'_>, on_true: TensorRead<'_>, on_false: TensorRead<'_>) => elementwise::select_read_with_pool);
    delegate_ternary_map_with_pool!(clamp_read(input: TensorRead<'_>, lower: TensorRead<'_>, upper: TensorRead<'_>) => elementwise::clamp_read_with_pool);
}

impl TensorAnalytic for CpuEngine {
    // Analytic
    delegate_unary_map_with_pool!(exp_read(input: TensorRead<'_>) => analytic::exp_read_with_pool);
    delegate_unary_map_with_pool!(log_read(input: TensorRead<'_>) => analytic::log_read_with_pool);
    delegate_unary_map_with_pool!(sin_read(input: TensorRead<'_>) => analytic::sin_read_with_pool);
    delegate_unary_map_with_pool!(cos_read(input: TensorRead<'_>) => analytic::cos_read_with_pool);
    delegate_unary_map_with_pool!(tanh_read(input: TensorRead<'_>) => analytic::tanh_read_with_pool);
    delegate_unary_map_with_pool!(sqrt_read(input: TensorRead<'_>) => analytic::sqrt_read_with_pool);
    delegate_unary_map_with_pool!(rsqrt_read(input: TensorRead<'_>) => analytic::rsqrt_read_with_pool);
    delegate_binary_map_with_pool!(pow_read(lhs: TensorRead<'_>, rhs: TensorRead<'_>) => analytic::pow_read_with_pool);
    delegate_unary_map_with_pool!(expm1_read(input: TensorRead<'_>) => analytic::expm1_read_with_pool);
    delegate_unary_map_with_pool!(log1p_read(input: TensorRead<'_>) => analytic::log1p_read_with_pool);
    delegate_unary_map_with_pool!(erf_read(input: TensorRead<'_>) => analytic::erf_read_with_pool);
    delegate_unary_map_with_pool!(erfc_read(input: TensorRead<'_>) => analytic::erfc_read_with_pool);

    fn xlogy_read(&mut self, lhs: TensorRead<'_>, rhs: TensorRead<'_>) -> crate::Result<Tensor> {
        let elements = broadcast_elements_upper_bound(lhs.shape(), rhs.shape());
        let may_parallel = self
            .resources
            .may_parallelize(strided_basic::execution::KernelClass::Map, elements)
            || elements.saturating_mul(dtype_byte_size_upper(lhs.dtype()))
                > crate::parallel::MIN_BYTES_PER_TASK;
        self.run_native_gated(may_parallel, |exec, buffers| {
            analytic::xlogy_read_with_pool(buffers, lhs, rhs, exec)
        })
    }

    fn activation_read(
        &mut self,
        op: ActivationOp,
        input: TensorRead<'_>,
    ) -> crate::Result<Tensor> {
        crate::blas1::validate_cpu_read(op.label(), &input)?;
        activation::count_activation_kernel_entry();
        let elements = shape_elements_saturating(input.shape());
        let may_parallel = self.resources.has_team()
            && (elements.saturating_mul(dtype_byte_size_upper(input.dtype()))
                > crate::parallel::MIN_BYTES_PER_TASK
                || (input.as_tensor().is_none()
                    && self.resources.may_parallelize_strided_copy(elements)));
        self.run_native_gated(may_parallel, |exec, buffers| {
            activation::activation_read_with_pool(buffers, op, input, exec)
        })
    }
}

impl TensorStructural for CpuEngine {
    // Structural
    fn to_contiguous_read(&mut self, input: TensorRead<'_>) -> crate::Result<Tensor> {
        // Preserve the host-compact entry policy. Managed copies must enter
        // the configured execution scope for provider mapping and allocation,
        // just as views enter it for strided materialization.
        if input.as_tensor().is_none() {
            // Only a view counts as staging: an owned read is already compact,
            // and the copy below is this method's contract, not a hidden one.
            self.resources.count_read_staging();
        }
        let domain = self.shared_allocation_domain().cloned();
        if matches!(input, TensorRead::Tensor(_)) && input.backend_family().is_none() {
            self.check_entry("CpuEngine::to_contiguous_read")?;
            // An owned compact read copies on the host and fans out nowhere.
            return materialize_tensor_read_in_domain(
                &mut self.buffers,
                "CpuEngine::to_contiguous_read",
                input,
                domain.as_deref(),
                threadteam::Exec::serial(),
            );
        }
        self.run_native_with_exec(|exec, buffers| {
            materialize_tensor_read_in_domain(
                buffers,
                "CpuEngine::to_contiguous_read",
                input,
                domain.as_deref(),
                exec,
            )
        })
    }

    fn copy_read_into(&mut self, src: TensorRead<'_>, dst: TensorWrite<'_>) -> crate::Result<()> {
        let may_parallel = self
            .resources
            .may_parallelize_strided_copy(shape_elements_saturating(src.shape()));
        self.run_native_gated(may_parallel, |exec, _| {
            copy_tensor_read_into("CpuEngine::copy_read_into", src, dst, exec)
        })
    }

    fn transpose_read(&mut self, input: TensorRead<'_>, perm: &[usize]) -> crate::Result<Tensor> {
        let may_parallel = self
            .resources
            .may_parallelize_strided_copy(shape_elements_saturating(input.shape()));
        self.run_native_gated(may_parallel, |exec, buffers| {
            structural::transpose_read_with_pool(buffers, input, perm, exec)
        })
    }

    fn reshape_read(&mut self, input: TensorRead<'_>, shape: &[usize]) -> crate::Result<Tensor> {
        self.check_entry("CpuEngine::reshape_read")?;
        // INVARIANT: a compact input keeps the serial host copy and its typed
        // refusal for an external payload, without the engine entry, a token or
        // a pool buffer, unless the copy can pay for a fork. The pre-entry gate
        // (`reshape_may_use_pool`) asks the same predicate as the in-entry gate
        // with the cheapest dispatch cost any token could charge, so a `false`
        // there is final; otherwise the token decides (`reshape_uses_pool`).
        // `run_native_with_exec` (not a fresh run) keeps the input placement
        // that the copy puts on the output, as the reshape contract requires.
        if let TensorRead::Tensor(tensor) = &input {
            if !structural::reshape_may_use_pool(
                tensor,
                self.thread_budget(),
                self.dispatch_costs(),
            )? {
                return structural::reshape(tensor, shape);
            }
            return self.run_native_with_exec(|exec, buffers| {
                if let TensorRead::Tensor(tensor) = &input {
                    if !structural::reshape_uses_pool(tensor, &exec)? {
                        return structural::reshape(tensor, shape);
                    }
                }
                structural::reshape_read_with_pool(buffers, input, shape, exec)
            });
        }
        self.run_native_with_exec(|exec, buffers| {
            structural::reshape_read_with_pool(buffers, input, shape, exec)
        })
    }

    fn broadcast_in_dim_read(
        &mut self,
        input: TensorRead<'_>,
        shape: &[usize],
        dims: &[usize],
    ) -> crate::Result<Tensor> {
        let may_parallel = self
            .resources
            .may_parallelize_strided_copy(shape_elements_saturating(shape));
        self.run_native_gated(may_parallel, |exec, buffers| {
            structural::broadcast_in_dim_read_with_pool(buffers, input, shape, dims, exec)
        })
    }

    fn tril_read(
        &mut self,
        input: tenferro_tensor::TensorRead<'_>,
        k: i64,
    ) -> crate::Result<Tensor> {
        let elements = shape_elements_saturating(input.shape());
        self.run_native_for_elements(
            strided_basic::execution::KernelClass::Map,
            elements,
            |exec, buffers| structural::tril_read_with_pool(buffers, input, k, exec),
        )
    }

    fn triu_read(
        &mut self,
        input: tenferro_tensor::TensorRead<'_>,
        k: i64,
    ) -> crate::Result<Tensor> {
        let elements = shape_elements_saturating(input.shape());
        self.run_native_for_elements(
            strided_basic::execution::KernelClass::Map,
            elements,
            |exec, buffers| structural::triu_read_with_pool(buffers, input, k, exec),
        )
    }

    fn extract_diagonal_read(
        &mut self,
        input: tenferro_tensor::TensorRead<'_>,
        axis_a: usize,
        axis_b: usize,
    ) -> crate::Result<Tensor> {
        let elements = shape_elements_saturating(input.shape());
        self.run_native_for_elements(
            strided_basic::execution::KernelClass::Map,
            elements,
            |exec, buffers| {
                structural::extract_diagonal_read_with_pool(buffers, input, axis_a, axis_b, exec)
            },
        )
    }

    fn embed_diagonal_read(
        &mut self,
        input: tenferro_tensor::TensorRead<'_>,
        axis_a: usize,
        axis_b: usize,
    ) -> crate::Result<Tensor> {
        let max_dim = input.shape().iter().copied().max().unwrap_or(1);
        let elements = shape_elements_saturating(input.shape()).saturating_mul(max_dim);
        self.run_native_for_elements(
            strided_basic::execution::KernelClass::Map,
            elements,
            |exec, buffers| {
                structural::embed_diagonal_read_with_pool(buffers, input, axis_a, axis_b, exec)
            },
        )
    }

    delegate_unary_map_with_pool!(cast_read(input: tenferro_tensor::TensorRead<'_>, to: crate::DType) => structural::cast_read_with_pool);
}

impl TensorReduction for CpuEngine {
    // Reduction

    fn reduce_sum_read(&mut self, input: TensorRead<'_>, axes: &[usize]) -> crate::Result<Tensor> {
        let elements = shape_elements_saturating(input.shape());
        // An owned tensor with axes to reduce goes straight to `reduce_sum`, which
        // validates the axes itself (#2769 D2).
        if let (TensorRead::Tensor(t), false) = (&input, axes.is_empty()) {
            let t: &Tensor = t;
            return self.run_native_with_plans_for_elements(
                strided_basic::execution::KernelClass::Map,
                elements,
                |exec, _buffers, plans| reduction::reduce_sum_planned(Some(plans), t, axes, exec),
            );
        }
        self.run_native_with_plans_for_elements(
            strided_basic::execution::KernelClass::Map,
            elements,
            |exec, buffers, plans| {
                reduction::reduce_sum_read(Some(plans), buffers, input, axes, exec)
            },
        )
    }

    fn reduce_sum_squares_read(
        &mut self,
        input: TensorRead<'_>,
        axes: &[usize],
    ) -> crate::Result<Tensor> {
        let elements = shape_elements_saturating(input.shape());
        self.run_native_for_elements(
            strided_basic::execution::KernelClass::Map,
            elements,
            |exec, buffers| reduction::reduce_sum_squares_read(buffers, input, axes, exec),
        )
    }

    fn reduce_abs_sum_read(
        &mut self,
        input: TensorRead<'_>,
        axes: &[usize],
    ) -> crate::Result<Tensor> {
        let elements = shape_elements_saturating(input.shape());
        self.run_native_for_elements(
            strided_basic::execution::KernelClass::Map,
            elements,
            |exec, buffers| reduction::reduce_abs_sum_read(buffers, input, axes, exec),
        )
    }

    fn reduce_prod_read(&mut self, input: TensorRead<'_>, axes: &[usize]) -> crate::Result<Tensor> {
        let elements = shape_elements_saturating(input.shape());
        self.run_native_for_elements(
            strided_basic::execution::KernelClass::Map,
            elements,
            |exec, buffers| reduction::reduce_prod_read(buffers, input, axes, exec),
        )
    }

    fn reduce_max_read(&mut self, input: TensorRead<'_>, axes: &[usize]) -> crate::Result<Tensor> {
        let elements = shape_elements_saturating(input.shape());
        self.run_native_for_elements(
            strided_basic::execution::KernelClass::Map,
            elements,
            |exec, buffers| reduction::reduce_max_read(buffers, input, axes, exec),
        )
    }

    fn reduce_min_read(&mut self, input: TensorRead<'_>, axes: &[usize]) -> crate::Result<Tensor> {
        let elements = shape_elements_saturating(input.shape());
        self.run_native_for_elements(
            strided_basic::execution::KernelClass::Map,
            elements,
            |exec, buffers| reduction::reduce_min_read(buffers, input, axes, exec),
        )
    }
}

impl CpuEngine {
    fn execute_dot_allocated(
        &mut self,
        cache_slot: Option<usize>,
        lhs: TensorRead<'_>,
        rhs: TensorRead<'_>,
        config: &DotGeneralConfig,
        lhs_conj: bool,
        rhs_conj: bool,
    ) -> crate::Result<Tensor> {
        let dtype = lhs.dtype();
        if rhs.dtype() != dtype {
            return Err(tenferro_cpu_basic::dtype_mismatch_or_disabled(
                "dot_general",
                dtype,
                rhs.dtype(),
            ));
        }
        let output_shape = tenferro_tensor::backend::dot_general_output_shape(
            lhs.shape(),
            rhs.shape(),
            config,
            "dot_general",
        )?;
        let accumulation = DotGeneralAccumulation {
            lhs_conj,
            rhs_conj,
            alpha: ContractionScalar::one(dtype)?,
            beta: ContractionScalar::zero(dtype)?,
        };
        if matches!(dtype, DType::F32 | DType::F64 | DType::C32 | DType::C64) {
            return self.run_contraction(|exec, buffers, plans| {
                crate::contraction::dot_fresh(
                    exec,
                    buffers,
                    plans,
                    cache_slot,
                    lhs,
                    rhs,
                    config,
                    accumulation,
                    output_shape,
                )
            });
        }
        let mut output = allocate_dot_output(&mut self.buffers, dtype, output_shape)?;
        self.dot_general_read_into_accum_cached(
            cache_slot,
            lhs,
            rhs,
            config,
            accumulation,
            TensorWrite::from_tensor(&mut output),
        )?;
        Ok(output)
    }
}

/// The engine's GEMM entries.
///
/// These run on the engine's pool within its budget: `threadteam` owns every CPU thread a call
/// starts, and no external library sizes itself from a process-wide thread setting. A caller that
/// wants independent GEMMs on lanes of one context forks the bundle that
/// [`CpuEngine::with_exec`] lends and runs a cpueinsum plan per lane. See the "Lanes" section of
/// `docs/guides/cpu-execution.md`.
///
/// # Examples
///
/// ```
/// use tenferro_cpu::CpuEngine;
/// use tenferro_tensor::{DotGeneralConfig, Tensor, TensorDot, TensorRead};
///
/// let a = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 3.0, 2.0, 4.0])?;
/// let identity = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 0.0, 0.0, 1.0])?;
/// let config = DotGeneralConfig {
///     lhs_contracting_dims: [1].as_slice().into(),
///     rhs_contracting_dims: [0].as_slice().into(),
///     lhs_batch_dims: [].as_slice().into(),
///     rhs_batch_dims: [].as_slice().into(),
/// };
/// let mut engine = CpuEngine::serial();
/// let product = engine.dot_general_read(
///     TensorRead::from_tensor(&a),
///     TensorRead::from_tensor(&identity),
///     &config,
/// )?;
/// assert_eq!(product.as_slice::<f64>()?, &[1.0, 3.0, 2.0, 4.0]);
/// # Ok::<(), tenferro_tensor::Error>(())
/// ```
impl TensorDot for CpuEngine {
    fn dot_general_read(
        &mut self,
        lhs: TensorRead<'_>,
        rhs: TensorRead<'_>,
        config: &DotGeneralConfig,
    ) -> crate::Result<Tensor> {
        let slot = eager_dot_cache_slot(
            self.plans.contraction_capacity(),
            &lhs,
            &rhs,
            config,
            false,
            false,
        );
        self.execute_dot_allocated(slot, lhs, rhs, config, false, false)
    }

    fn dot_general_with_conj_read(
        &mut self,
        lhs: TensorRead<'_>,
        rhs: TensorRead<'_>,
        config: &DotGeneralConfig,
        lhs_conj: bool,
        rhs_conj: bool,
    ) -> crate::Result<Tensor> {
        // The contraction lane dispatches on the read's view and consumes its
        // strides, so a conjugated operand needs no staging copy here (#2214).
        let slot = eager_dot_cache_slot(
            self.plans.contraction_capacity(),
            &lhs,
            &rhs,
            config,
            lhs_conj,
            rhs_conj,
        );
        self.execute_dot_allocated(slot, lhs, rhs, config, lhs_conj, rhs_conj)
    }

    fn dot_general_read_into(
        &mut self,
        lhs: TensorRead<'_>,
        rhs: TensorRead<'_>,
        config: &DotGeneralConfig,
        out: TensorWrite<'_>,
    ) -> crate::Result<()> {
        let accumulation = DotGeneralAccumulation::overwrite(lhs.dtype())?;
        self.dot_general_read_into_accum(lhs, rhs, config, accumulation, out)
    }

    fn dot_general_read_into_accum(
        &mut self,
        lhs: TensorRead<'_>,
        rhs: TensorRead<'_>,
        config: &DotGeneralConfig,
        accumulation: DotGeneralAccumulation,
        mut out: TensorWrite<'_>,
    ) -> crate::Result<()> {
        if let Some(result) = self.dot_rank2_l1(&lhs, &rhs, config, &accumulation, &mut out) {
            return result;
        }
        let slot = eager_dot_cache_slot(
            self.plans.contraction_capacity(),
            &lhs,
            &rhs,
            config,
            accumulation.lhs_conj,
            accumulation.rhs_conj,
        );
        self.dot_general_read_into_accum_cached(slot, lhs, rhs, config, accumulation, out)
    }
}

impl SessionCachedDot for CpuEngine {
    fn dot_general_read_cached(
        &mut self,
        cache_slot: Option<usize>,
        lhs: TensorRead<'_>,
        rhs: TensorRead<'_>,
        config: &DotGeneralConfig,
    ) -> crate::Result<Tensor> {
        // The caller's slot reaches the same plan cache (keyed by layout, config
        // and conjugation), so a view operand is consumed instead of staged
        // (#2214). Do not copy CUDA's policy of ignoring the slot.
        self.execute_dot_allocated(cache_slot, lhs, rhs, config, false, false)
    }

    fn dot_general_with_conj_read_cached(
        &mut self,
        cache_slot: Option<usize>,
        lhs: TensorRead<'_>,
        rhs: TensorRead<'_>,
        config: &DotGeneralConfig,
        lhs_conj: bool,
        rhs_conj: bool,
    ) -> crate::Result<Tensor> {
        self.execute_dot_allocated(cache_slot, lhs, rhs, config, lhs_conj, rhs_conj)
    }

    fn dot_general_read_into_accum_cached(
        &mut self,
        cache_slot: Option<usize>,
        lhs: TensorRead<'_>,
        rhs: TensorRead<'_>,
        config: &DotGeneralConfig,
        accumulation: DotGeneralAccumulation,
        out: TensorWrite<'_>,
    ) -> crate::Result<()> {
        let mut out = out;
        if matches!(
            lhs.dtype(),
            DType::F32 | DType::F64 | DType::C32 | DType::C64
        ) {
            return self.run_contraction(|exec, _buffers, plans| {
                let validated = crate::dot_runtime::validate_dot_general(
                    &lhs,
                    &rhs,
                    &out,
                    config,
                    accumulation,
                )?;
                crate::contraction::dot_into(
                    exec,
                    plans,
                    cache_slot,
                    &lhs,
                    &rhs,
                    config,
                    accumulation,
                    &validated,
                    &mut out,
                )
                .map(|_route| ())
            });
        }
        // Only floating and complex contractions have a CPU numerical route;
        // integer and Bool operands are rejected before the output is touched.
        Err(tenferro_cpu_basic::unsupported_dtype_or_disabled(
            "dot_general",
            lhs.dtype(),
            crate::cpu_contraction_unsupported_dtype_message(lhs.dtype()),
        ))
    }
}

impl TensorIndexing for CpuEngine {
    // Indexing
    fn gather_read(
        &mut self,
        operand: tenferro_tensor::TensorRead<'_>,
        start_indices: tenferro_tensor::TensorRead<'_>,
        config: &GatherConfig,
    ) -> crate::Result<Tensor> {
        self.run_native_with_plans(|exec, buffers, cache| {
            indexing::gather_read_with_pool(buffers, cache, operand, start_indices, config, exec)
        })
    }
    fn dynamic_update_slice_read(
        &mut self,
        operand: tenferro_tensor::TensorRead<'_>,
        update: tenferro_tensor::TensorRead<'_>,
        starts: tenferro_tensor::TensorRead<'_>,
    ) -> crate::Result<Tensor> {
        self.run_native_with_plans(|exec, buffers, cache| {
            indexing::dynamic_update_slice_read_with_pool(
                buffers, cache, operand, update, starts, exec,
            )
        })
    }
    fn scatter_read(
        &mut self,
        operand: tenferro_tensor::TensorRead<'_>,
        indices: tenferro_tensor::TensorRead<'_>,
        updates: tenferro_tensor::TensorRead<'_>,
        config: &ScatterConfig,
    ) -> crate::Result<Tensor> {
        self.run_native_with_plans(|exec, buffers, cache| {
            indexing::scatter_read_with_pool(
                buffers, cache, operand, indices, updates, config, exec,
            )
        })
    }
    fn slice_read(
        &mut self,
        input: tenferro_tensor::TensorRead<'_>,
        config: &SliceConfig,
    ) -> crate::Result<Tensor> {
        self.run_native_with_exec(|exec, buffers| {
            indexing::slice_read_with_pool(buffers, input, config, exec)
        })
    }
    fn dynamic_slice_read(
        &mut self,
        input: tenferro_tensor::TensorRead<'_>,
        starts: tenferro_tensor::TensorRead<'_>,
        slice_sizes: &[usize],
    ) -> crate::Result<Tensor> {
        self.run_native_with_plans(|exec, buffers, cache| {
            indexing::dynamic_slice_read_with_pool(buffers, cache, input, starts, slice_sizes, exec)
        })
    }
    fn pad_read(
        &mut self,
        input: tenferro_tensor::TensorRead<'_>,
        config: &PadConfig,
    ) -> crate::Result<Tensor> {
        self.run_native_with_exec(|exec, buffers| {
            indexing::pad_read_with_pool(buffers, input, config, exec)
        })
    }
    fn concatenate_read(
        &mut self,
        inputs: &[tenferro_tensor::TensorRead<'_>],
        axis: usize,
    ) -> crate::Result<Tensor> {
        self.run_native_with_exec(|exec, buffers| {
            indexing::concatenate_read_with_pool(buffers, inputs, axis, exec)
        })
    }
    fn reverse_read(
        &mut self,
        input: tenferro_tensor::TensorRead<'_>,
        axes: &[usize],
    ) -> crate::Result<Tensor> {
        self.run_native_with_exec(|exec, buffers| {
            indexing::reverse_read_with_pool(buffers, input, axes, exec)
        })
    }
}

/// Typed view canonicalization runs on the engine.
impl<T, R> tenferro_tensor::TensorViewCanonicalization<T, R> for CpuEngine
where
    T: tenferro_tensor::TensorScalar + PoolScalar,
    R: tenferro_tensor::TensorRank,
    R::Shape: Send + Sync,
    R::Strides: Send + Sync,
{
    fn to_contiguous(
        &mut self,
        view: &tenferro_tensor::TypedTensorView<'_, T, R>,
    ) -> crate::Result<TypedTensor<T, R>> {
        self.run_native_with_exec(|exec, buffers| {
            crate::structural::typed_materialize_view_with_pool(
                buffers,
                view,
                "CpuEngine::to_contiguous",
                exec,
            )
        })
    }

    fn copy_into(
        &mut self,
        src: &tenferro_tensor::TypedTensorView<'_, T, R>,
        dst: &mut tenferro_tensor::TypedTensorViewMut<'_, T, R>,
    ) -> crate::Result<()> {
        self.run_native_with_exec(|exec, _| {
            crate::structural::typed_copy_view_into(src, dst, "CpuEngine::copy_into", exec)
        })
    }
}

impl TensorRandom for CpuEngine {
    fn rng_split_read(
        &mut self,
        key: TensorRead<'_>,
        algorithm: RngAlgorithm,
        shape: &[usize],
    ) -> crate::Result<Tensor> {
        self.check_entry("CpuEngine::rng_split_read")?;
        crate::random::split_read(self, algorithm, key, shape)
    }

    fn rng_fold_in_read(
        &mut self,
        key: TensorRead<'_>,
        data: TensorRead<'_>,
        algorithm: RngAlgorithm,
    ) -> crate::Result<Tensor> {
        self.check_entry("CpuEngine::rng_fold_in_read")?;
        crate::random::fold_in_read(self, algorithm, key, data)
    }

    fn rng_uniform_read(
        &mut self,
        key: TensorRead<'_>,
        algorithm: RngAlgorithm,
        dtype: DType,
        shape: &[usize],
    ) -> crate::Result<Tensor> {
        self.check_entry("CpuEngine::rng_uniform_read")?;
        crate::random::uniform_read(self, algorithm, key, dtype, shape)
    }

    fn rng_normal_read(
        &mut self,
        key: TensorRead<'_>,
        algorithm: RngAlgorithm,
        dtype: DType,
        shape: &[usize],
    ) -> crate::Result<Tensor> {
        self.check_entry("CpuEngine::rng_normal_read")?;
        crate::random::normal_read(self, algorithm, key, dtype, shape)
    }

    fn rng_integer_read(
        &mut self,
        key: TensorRead<'_>,
        lo: TensorRead<'_>,
        hi: TensorRead<'_>,
        algorithm: RngAlgorithm,
        dtype: DType,
        shape: &[usize],
    ) -> crate::Result<Tensor> {
        self.check_entry("CpuEngine::rng_integer_read")?;
        crate::random::integer_read(self, algorithm, key, lo, hi, dtype, shape)
    }
}

impl TensorBuffer for CpuEngine {
    fn reclaim_buffer(&mut self, tensor: Tensor) {
        crate::backend::reclaim_tensor(&mut self.buffers, tensor);
    }

    fn buffer_retention_limit_bytes(&self) -> Option<usize> {
        Some(self.buffer_pool_limit_bytes())
    }

    fn set_buffer_retention_limit_bytes(&mut self, bytes: usize) {
        self.set_buffer_pool_limit_bytes(bytes);
    }
}

impl TensorFusion for CpuEngine {
    fn execute_elementwise_fusion(
        &mut self,
        inputs: &[&Tensor],
        plan: &ElementwiseFusionPlan,
    ) -> crate::Result<Option<Vec<Tensor>>> {
        // Without the `fused` feature this engine offers no fusion: `Ok(None)` is the trait's own
        // answer for "not executed here", so the caller runs the unfused ops.
        #[cfg(feature = "fused")]
        {
            self.run_native_with_exec(|exec, buffers| {
                tenferro_cpu_fused::elementwise_fusion_with_pool(buffers, inputs, plan, exec)
            })
        }
        #[cfg(not(feature = "fused"))]
        {
            let _ = (inputs, plan);
            Ok(None)
        }
    }

    fn execute_broadcast_multiply(
        &mut self,
        lhs: TensorRead<'_>,
        lhs_shape: &[usize],
        lhs_dims: &[usize],
        rhs: TensorRead<'_>,
        rhs_shape: &[usize],
        rhs_dims: &[usize],
    ) -> crate::Result<Option<Tensor>> {
        self.run_native_with_exec(|exec, buffers| {
            elementwise::broadcast_multiply_read_with_pool(
                buffers, lhs, lhs_shape, lhs_dims, rhs, rhs_shape, rhs_dims, exec,
            )
        })
    }

    fn execute_broadcast_multiply_value(
        &mut self,
        lhs: TensorRead<'_>,
        lhs_shape: &[usize],
        lhs_dims: &[usize],
        rhs: TensorRead<'_>,
        rhs_shape: &[usize],
        rhs_dims: &[usize],
    ) -> crate::Result<Option<TensorValue>> {
        self.run_native_with_exec(|exec, buffers| {
            elementwise::broadcast_multiply_value_with_pool_and_tag(
                buffers,
                lhs,
                lhs_shape,
                lhs_dims,
                rhs,
                rhs_shape,
                rhs_dims,
                |_| {},
                exec,
            )
        })
    }
}

impl Engine for CpuEngine {
    fn vdot_read(&mut self, lhs: TensorRead<'_>, rhs: TensorRead<'_>) -> crate::Result<Tensor> {
        tenferro_tensor::backend::validate_vdot_read(&lhs, &rhs)?;
        crate::blas1::validate_cpu_read("Engine::vdot_read", &lhs)?;
        crate::blas1::validate_cpu_read("Engine::vdot_read", &rhs)?;
        let element_count = tenferro_tensor::validate::checked_shape_product(
            "Engine::vdot_read",
            "shape",
            lhs.shape(),
        )?;
        let (lhs, rhs, rank) = if lhs.shape().len() > 2
            && lhs.is_col_major_contiguous()?
            && rhs.is_col_major_contiguous()?
        {
            (
                flatten_compact_read(lhs, element_count)?,
                flatten_compact_read(rhs, element_count)?,
                1,
            )
        } else {
            let rank = lhs.shape().len();
            (lhs, rhs, rank)
        };
        let axes = (0..rank).collect::<tinyvec::TinyVec<[usize; 4]>>();
        let config = DotGeneralConfig {
            lhs_contracting_dims: axes.clone(),
            rhs_contracting_dims: axes,
            lhs_batch_dims: Default::default(),
            rhs_batch_dims: Default::default(),
        };
        self.execute_dot_allocated(None, lhs, rhs, &config, true, false)
    }

    fn norm_squared_read(&mut self, input: TensorRead<'_>) -> crate::Result<Tensor> {
        tenferro_tensor::backend::validate_norm_squared_read(&input)?;
        crate::blas1::validate_cpu_read("Engine::norm_squared_read", &input)?;
        let elements = shape_elements_saturating(input.shape());
        self.run_native_for_elements(
            strided_basic::execution::KernelClass::Map,
            elements,
            |exec, buffers| reduction::norm_squared_read(buffers, input, exec),
        )
    }

    fn norm_read(&mut self, input: TensorRead<'_>) -> crate::Result<Tensor> {
        tenferro_tensor::backend::validate_norm_read(&input)?;
        crate::blas1::validate_cpu_read("Engine::norm_read", &input)?;
        let elements = shape_elements_saturating(input.shape());
        self.run_native_for_elements(
            strided_basic::execution::KernelClass::Map,
            elements,
            |exec, buffers| reduction::norm_read(buffers, input, exec),
        )
    }

    fn softmax_read(
        &mut self,
        input: TensorRead<'_>,
        axis: usize,
    ) -> crate::Result<Option<Tensor>> {
        crate::blas1::validate_cpu_read("softmax", &input)?;
        // Without `nn` there is no fused softmax kernel: `Ok(None)` keeps the composite softmax.
        #[cfg(feature = "nn")]
        {
            self.run_native_with_exec(|exec, buffers| {
                softmax::softmax_read_with_pool(buffers, input, axis, exec)
            })
        }
        #[cfg(not(feature = "nn"))]
        {
            let _ = (input, axis);
            Ok(None)
        }
    }

    fn softmax_row_read(
        &mut self,
        input: TensorRead<'_>,
        mask: Option<TensorRead<'_>>,
        axis: usize,
        log: bool,
    ) -> crate::Result<Option<Tensor>> {
        crate::blas1::validate_cpu_read("softmax_row", &input)?;
        if let Some(ref m) = mask {
            crate::blas1::validate_cpu_read("softmax_row", m)?;
        }
        #[cfg(feature = "nn")]
        {
            self.run_native_with_exec(|exec, buffers| {
                softmax::softmax_row_read_with_pool(buffers, input, mask, axis, log, exec)
            })
        }
        #[cfg(not(feature = "nn"))]
        {
            let _ = (input, mask, axis, log);
            Ok(None)
        }
    }

    fn softmax_row_vjp_read(
        &mut self,
        output: TensorRead<'_>,
        cotangent: TensorRead<'_>,
        mask: Option<TensorRead<'_>>,
        axis: usize,
        log: bool,
    ) -> crate::Result<Option<Tensor>> {
        crate::blas1::validate_cpu_read("softmax_row_vjp", &output)?;
        crate::blas1::validate_cpu_read("softmax_row_vjp", &cotangent)?;
        if let Some(ref m) = mask {
            crate::blas1::validate_cpu_read("softmax_row_vjp", m)?;
        }
        #[cfg(feature = "nn")]
        {
            self.run_native_with_exec(|exec, buffers| {
                softmax::softmax_row_vjp_read_with_pool(
                    buffers, output, cotangent, mask, axis, log, exec,
                )
            })
        }
        #[cfg(not(feature = "nn"))]
        {
            let _ = (output, cotangent, mask, axis, log);
            Ok(None)
        }
    }

    fn norm_row_read(
        &mut self,
        input: TensorRead<'_>,
        weight: Option<TensorRead<'_>>,
        bias: Option<TensorRead<'_>>,
        params: tenferro_tensor::backend::NormRowParams,
    ) -> crate::Result<Option<tenferro_tensor::backend::NormRowForward>> {
        crate::blas1::validate_cpu_read("norm_row", &input)?;
        for read in [weight.as_ref(), bias.as_ref()].into_iter().flatten() {
            crate::blas1::validate_cpu_read("norm_row", read)?;
        }
        #[cfg(feature = "nn")]
        {
            self.run_native_with_exec(|exec, buffers| {
                crate::norm_row::norm_row_read_with_pool(buffers, input, weight, bias, params, exec)
            })
        }
        #[cfg(not(feature = "nn"))]
        {
            let _ = (input, weight, bias, params);
            Ok(None)
        }
    }

    fn norm_row_vjp_input_read(
        &mut self,
        input: TensorRead<'_>,
        stats: tenferro_tensor::backend::NormRowStats<'_>,
        weight: Option<TensorRead<'_>>,
        cotangent: TensorRead<'_>,
        axis: usize,
    ) -> crate::Result<Option<Tensor>> {
        const OP: &str = "norm_row_vjp_input";
        crate::blas1::validate_cpu_read(OP, &input)?;
        crate::blas1::validate_cpu_read(OP, &cotangent)?;
        crate::blas1::validate_cpu_read(OP, &stats.inv)?;
        for read in [stats.mean.as_ref(), weight.as_ref()].into_iter().flatten() {
            crate::blas1::validate_cpu_read(OP, read)?;
        }
        #[cfg(feature = "nn")]
        {
            self.run_native_with_exec(|exec, buffers| {
                crate::norm_row::norm_row_vjp_input_read_with_pool(
                    buffers, input, stats, weight, cotangent, axis, exec,
                )
            })
        }
        #[cfg(not(feature = "nn"))]
        {
            let _ = (input, stats, weight, cotangent, axis);
            Ok(None)
        }
    }

    fn norm_row_vjp_params_read(
        &mut self,
        input: TensorRead<'_>,
        stats: tenferro_tensor::backend::NormRowStats<'_>,
        cotangent: TensorRead<'_>,
        axis: usize,
        has_weight: bool,
        has_bias: bool,
    ) -> crate::Result<Option<tenferro_tensor::backend::NormRowParamGrads>> {
        const OP: &str = "norm_row_vjp_params";
        crate::blas1::validate_cpu_read(OP, &input)?;
        crate::blas1::validate_cpu_read(OP, &cotangent)?;
        crate::blas1::validate_cpu_read(OP, &stats.inv)?;
        if let Some(mean) = stats.mean.as_ref() {
            crate::blas1::validate_cpu_read(OP, mean)?;
        }
        #[cfg(feature = "nn")]
        {
            self.run_native_with_exec(|exec, buffers| {
                crate::norm_row::norm_row_vjp_params_read_with_pool(
                    buffers,
                    input,
                    stats,
                    cotangent,
                    axis,
                    (has_weight, has_bias),
                    exec,
                )
            })
        }
        #[cfg(not(feature = "nn"))]
        {
            let _ = (input, stats, cotangent, axis, has_weight, has_bias);
            Ok(None)
        }
    }

    fn axpby_read_into_accum(
        &mut self,
        alpha: ContractionScalar,
        x: TensorRead<'_>,
        beta: ContractionScalar,
        y: TensorWrite<'_>,
    ) -> crate::Result<()> {
        tenferro_tensor::backend::validate_axpby_read_into_accum(alpha, &x, beta, &y)?;
        let elements = shape_elements_saturating(y.shape());
        self.run_native_for_elements(
            strided_basic::execution::KernelClass::Map,
            elements,
            |exec, buffers| crate::blas1::axpby_read_into_accum(buffers, alpha, x, beta, y, exec),
        )
    }

    fn scale_read_into(
        &mut self,
        alpha: ContractionScalar,
        x: TensorRead<'_>,
        y: TensorWrite<'_>,
    ) -> crate::Result<()> {
        tenferro_tensor::backend::validate_scale_read_into(alpha, &x, &y)?;
        let elements = shape_elements_saturating(y.shape());
        self.run_native_for_elements(
            strided_basic::execution::KernelClass::Map,
            elements,
            |exec, buffers| crate::blas1::scale_read_into(buffers, alpha, x, y, exec),
        )
    }

    fn native_engine(&mut self) -> Option<tenferro_tensor::NativeSessionRef<'_>> {
        // SAFETY: `CpuEngineMarker` is private to this crate, and this is the
        // only place a token carrying it is created; it always points to a
        // `CpuEngine`, exclusively borrowed for the token lifetime.
        Some(unsafe { tenferro_tensor::NativeSessionRef::new::<CpuEngineMarker, _>(self) })
    }
}

#[cfg(test)]
mod tests;
