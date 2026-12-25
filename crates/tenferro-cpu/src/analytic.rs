use num_complex::{Complex32, Complex64};
use num_traits::{One, Zero};
use std::mem::MaybeUninit;
use strided_kernel::{map_into, map_into_uninit_with_kernel, reduce, zip_map2_into, StridedView};
use tenferro_core_ops::PrimitiveOpKind;

#[cfg(test)]
use super::typed_view;
use super::{typed_view_from_view, PooledUninitOutput};
use crate::backend::{as_overwrite_slots, copy_staged_into, TypedDestination};
use crate::buffer_pool::{BufferPool, PoolScalar};
use crate::simd_math::{self, VectorKernel};
use tenferro_tensor::{
    BackendId, CapabilityAxis, DType, Tensor, TensorRank, TensorRead, TensorScalar, TensorView,
    TensorWrite, TypedTensor, TypedTensorView,
};
use threadteam::Exec;
use tinyvec::TinyVec;

pub(crate) trait UnaryAnalyticElem: Copy + Clone + One + Zero {
    fn exp_elem(self) -> Self;
    fn log_elem(self) -> Self;
    fn sin_elem(self) -> Self;
    fn cos_elem(self) -> Self;
    fn tanh_elem(self) -> Self;
    fn sqrt_elem(self) -> Self;
    fn rsqrt_elem(self) -> Self;
    fn expm1_elem(self) -> Self;
    fn log1p_elem(self) -> Self;
}

/// Analytic functions defined only on the real floating dtypes.
pub(crate) trait RealAnalyticElem: Copy + Clone {
    fn erf_elem(self) -> Self;
    fn erfc_elem(self) -> Self;
    fn xlogy_elem(self, y: Self) -> Self;
}

pub(crate) trait PowElem: Copy + Clone + Zero {
    fn pow_elem(self, exponent: Self) -> Self;
}

pub(crate) trait IntegerPowElem:
    PowElem + TensorScalar + PoolScalar + Send + Sync + 'static
{
    fn is_negative_exponent(self) -> bool;
    fn wrapping_pow_nonnegative(self, exponent: Self) -> Self;
}

macro_rules! impl_real_analytic_elem {
    ($ty:ty, $erf:path, $erfc:path) => {
        impl RealAnalyticElem for $ty {
            fn erf_elem(self) -> Self {
                $erf(self)
            }

            fn erfc_elem(self) -> Self {
                $erfc(self)
            }

            fn xlogy_elem(self, y: Self) -> Self {
                if self == 0.0 && !y.is_nan() {
                    0.0
                } else {
                    self * y.ln()
                }
            }
        }

        impl UnaryAnalyticElem for $ty {
            fn exp_elem(self) -> Self {
                self.exp()
            }

            fn log_elem(self) -> Self {
                self.ln()
            }

            fn sin_elem(self) -> Self {
                self.sin()
            }

            fn cos_elem(self) -> Self {
                self.cos()
            }

            fn tanh_elem(self) -> Self {
                self.tanh()
            }

            fn sqrt_elem(self) -> Self {
                self.sqrt()
            }

            fn rsqrt_elem(self) -> Self {
                Self::one() / self.sqrt()
            }

            fn expm1_elem(self) -> Self {
                self.exp_m1()
            }

            fn log1p_elem(self) -> Self {
                self.ln_1p()
            }
        }

        impl PowElem for $ty {
            fn pow_elem(self, exponent: Self) -> Self {
                self.powf(exponent)
            }
        }
    };
}

macro_rules! impl_complex_analytic_elem {
    ($ty:ty) => {
        impl UnaryAnalyticElem for $ty {
            fn exp_elem(self) -> Self {
                self.exp()
            }

            fn log_elem(self) -> Self {
                self.ln()
            }

            fn sin_elem(self) -> Self {
                self.sin()
            }

            fn cos_elem(self) -> Self {
                self.cos()
            }

            fn tanh_elem(self) -> Self {
                self.tanh()
            }

            fn sqrt_elem(self) -> Self {
                self.sqrt()
            }

            fn rsqrt_elem(self) -> Self {
                Self::one() / self.sqrt()
            }

            fn expm1_elem(self) -> Self {
                // exp(z) - 1 = exp(x) cos(y) - 1 + i exp(x) sin(y), written as
                //   expm1(x) cos(y) - 2 sin^2(y/2) + i exp(x) sin(y)
                // so the leading O(x) and O(y^2) terms survive for |z| below
                // the spacing at 1, where `exp(z) - 1` rounds to zero.
                let (x, y) = (self.re, self.im);
                let exp_x_m1 = x.exp_m1();
                let sin_half_y = (0.5 * y).sin();
                Self::new(
                    exp_x_m1 * y.cos() - 2.0 * sin_half_y * sin_half_y,
                    (exp_x_m1 + 1.0) * y.sin(),
                )
            }

            fn log1p_elem(self) -> Self {
                // log(1 + z) = log|1 + z| + i atan2(y, 1 + x), with
                //   |1 + z| - 1 = (x (x + 2) + y^2) / (|1 + z| + 1)
                // passed to ln_1p; `log(1 + x)` would collapse for sub-ulp x.
                let (x, y) = (self.re, self.im);
                let w_re = 1.0 + x;
                let abs_w = w_re.hypot(y);
                let re = if abs_w < 1.5 {
                    ((x * (x + 2.0) + y * y) / (abs_w + 1.0)).ln_1p()
                } else {
                    abs_w.ln()
                };
                Self::new(re, y.atan2(w_re))
            }
        }

        impl PowElem for $ty {
            fn pow_elem(self, exponent: Self) -> Self {
                self.powc(exponent)
            }
        }
    };
}

// `erf`/`erfc` come from `libm` (a port of musl's correctly-rounded-within-1-ulp
// implementation): `f64::erf`/`f64::erfc` are unstable in std and no existing
// workspace dependency provides scalar fallbacks for them.
impl_real_analytic_elem!(f32, libm::erff, libm::erfcf);
impl_real_analytic_elem!(f64, libm::erf, libm::erfc);
impl_complex_analytic_elem!(Complex32);
impl_complex_analytic_elem!(Complex64);

macro_rules! impl_integer_pow_elem {
    ($ty:ty) => {
        impl PowElem for $ty {
            fn pow_elem(self, exponent: Self) -> Self {
                self.wrapping_pow_nonnegative(exponent)
            }
        }

        impl IntegerPowElem for $ty {
            fn is_negative_exponent(self) -> bool {
                self < 0
            }

            fn wrapping_pow_nonnegative(self, exponent: Self) -> Self {
                let mut base = self;
                let mut exp = exponent as u64;
                let mut acc: Self = 1;
                while exp != 0 {
                    if exp & 1 == 1 {
                        acc = acc.wrapping_mul(base);
                    }
                    exp >>= 1;
                    if exp != 0 {
                        base = base.wrapping_mul(base);
                    }
                }
                acc
            }
        }
    };
}

impl_integer_pow_elem!(i32);
impl_integer_pow_elem!(i64);

#[cfg(test)]
fn with_test_pool<T>(f: impl FnOnce(&mut BufferPool) -> T) -> T {
    let mut buffers = BufferPool::new();
    f(&mut buffers)
}

enum AnalyticReadView<'a> {
    F32(TypedTensorView<'a, f32>),
    F64(TypedTensorView<'a, f64>),
    I32(TypedTensorView<'a, i32>),
    I64(TypedTensorView<'a, i64>),
    Bool,
    C32(TypedTensorView<'a, Complex32>),
    C64(TypedTensorView<'a, Complex64>),
}

/// The typed tensor behind a read adapter's tensor, or the refusal this view reports for one.
fn analytic_read_operand<T: tenferro_tensor::TensorScalar>(
    tensor: &Tensor,
) -> crate::Result<&TypedTensor<T>> {
    tensor.as_typed::<T>().ok_or_else(|| {
        tenferro_cpu_basic::unsupported_dtype_or_disabled(
            "read_as_analytic_view",
            tensor.dtype(),
            "an externally defined payload has no analytic read view",
        )
    })
}

fn read_as_analytic_view(input: TensorRead<'_>) -> crate::Result<AnalyticReadView<'_>> {
    Ok(match input {
        TensorRead::Tensor(tensor) => match tensor.dtype() {
            #[cfg(feature = "dtype-f32")]
            DType::F32 => AnalyticReadView::F32(analytic_read_operand::<f32>(tensor)?.as_view()),
            #[cfg(feature = "dtype-f64")]
            DType::F64 => AnalyticReadView::F64(analytic_read_operand::<f64>(tensor)?.as_view()),
            #[cfg(feature = "dtype-i32")]
            DType::I32 => AnalyticReadView::I32(analytic_read_operand::<i32>(tensor)?.as_view()),
            #[cfg(feature = "dtype-i64")]
            DType::I64 => AnalyticReadView::I64(analytic_read_operand::<i64>(tensor)?.as_view()),
            #[cfg(feature = "dtype-c32")]
            DType::C32 => {
                AnalyticReadView::C32(analytic_read_operand::<Complex32>(tensor)?.as_view())
            }
            #[cfg(feature = "dtype-c64")]
            DType::C64 => {
                AnalyticReadView::C64(analytic_read_operand::<Complex64>(tensor)?.as_view())
            }
            #[cfg(feature = "dtype-bool")]
            DType::Bool => AnalyticReadView::Bool,
            // A caller-owned payload has no analytic read view.
            DType::External(type_id) => {
                return Err(tenferro_cpu_basic::unsupported_dtype_or_disabled(
                    "read_as_analytic_view",
                    DType::External(type_id),
                    "an externally defined payload has no analytic read view",
                ));
            }
            #[allow(unreachable_patterns)]
            other => {
                return Err(tenferro_cpu_basic::dtype_disabled(
                    "read_as_analytic_view",
                    other,
                ));
            }
        },
        #[cfg(feature = "dtype-f32")]
        TensorRead::View(TensorView::F32(view)) => AnalyticReadView::F32(view),
        #[cfg(feature = "dtype-f64")]
        TensorRead::View(TensorView::F64(view)) => AnalyticReadView::F64(view),
        #[cfg(feature = "dtype-i32")]
        TensorRead::View(TensorView::I32(view)) => AnalyticReadView::I32(view),
        #[cfg(feature = "dtype-i64")]
        TensorRead::View(TensorView::I64(view)) => AnalyticReadView::I64(view),
        #[cfg(feature = "dtype-bool")]
        TensorRead::View(TensorView::Bool(_)) => AnalyticReadView::Bool,
        #[cfg(feature = "dtype-c32")]
        TensorRead::View(TensorView::C32(view)) => AnalyticReadView::C32(view),
        #[cfg(feature = "dtype-c64")]
        TensorRead::View(TensorView::C64(view)) => AnalyticReadView::C64(view),
        #[allow(unreachable_patterns)]
        TensorRead::View(other) => {
            return Err(tenferro_cpu_basic::dtype_disabled("cpu", other.dtype()));
        }
    })
}

// Share the traversal for owned/read entrypoints while keeping F statically known.
//
// When `vector` names a kernel and both sides are compact column-major buffers over the same
// shape, the flat slices go to `simd_math` instead; `f` then only serves the general strided path.
fn map_unary<T: Copy + PoolScalar + 'static>(
    op: &'static str,
    output: &mut strided_kernel::StridedViewMut<'_, MaybeUninit<T>>,
    input: &StridedView<'_, T>,
    f: impl Fn(T) -> T + Copy + Sync,
    vector: VectorKernel,
    exec: Exec<'_>,
) -> crate::Result<()> {
    // `strided-kernel` owns the layout and the fanout: it hands the kernel the flat runs it already
    // knows about — the whole buffer when the operation runs sequentially, one block at a time on
    // the parallel path — and leaves everything else, including a run the kernel declines, to `f`.
    // A dtype without a kernel declines every run, which is how `C32`/`C64` keep the scalar path.
    map_into_uninit_with_kernel(
        output,
        input,
        |src, dst| simd_math::apply(vector, src, dst),
        f,
        exec,
    )
    .map_err(|err| crate::Error::backend_source(op, err))
}

fn typed_unary_view_with_pool<T, R>(
    op: &'static str,
    buffers: &mut BufferPool,
    input: &TypedTensorView<'_, T, R>,
    f: impl Fn(T) -> T + Copy + Sync,
    vector: VectorKernel,
    exec: Exec<'_>,
) -> crate::Result<TypedTensor<T>>
where
    T: Copy + PoolScalar + 'static,
    R: TensorRank,
{
    let mut out = PooledUninitOutput::<T>::new(buffers, input.shape())?;
    map_unary(
        op,
        &mut out.as_uninit_view_mut()?,
        &typed_view_from_view(op, input)?,
        f,
        vector,
        exec,
    )?;
    // SAFETY: the successful map replay writes every logical destination element.
    Ok(unsafe { out.assume_init_recycled()? })
}

pub(crate) fn typed_unary_view_tensor_with_pool<T, R>(
    op: &'static str,
    buffers: &mut BufferPool,
    input: &TypedTensorView<'_, T, R>,
    f: impl Fn(T) -> T + Copy + Sync,
    vector: VectorKernel,
    exec: Exec<'_>,
) -> crate::Result<Tensor>
where
    T: Copy + PoolScalar + TensorScalar + 'static,
    R: TensorRank,
{
    let out = typed_unary_view_with_pool(op, buffers, input, f, vector, exec)?;
    Ok(T::typed_tensor_into_tensor(out))
}

/// Overwrite `out` with the elementwise map of `input`, bit for bit the allocating result.
///
/// The destination is written directly when it is compact column-major, or when the operation has
/// no vector kernel for `T`. A strided destination of a vectorized operation is staged through the
/// pool: the vector kernels only take flat runs, and the scalar path rounds differently.
fn typed_unary_view_into<T, R>(
    op: &'static str,
    buffers: &mut BufferPool,
    input: &TypedTensorView<'_, T, R>,
    out: TensorWrite<'_>,
    f: impl Fn(T) -> T + Copy + Sync,
    vector: VectorKernel,
    mut exec: Exec<'_>,
) -> crate::Result<()>
where
    T: TypedDestination + Copy + 'static,
    R: TensorRank,
{
    let out = match T::typed_destination(out) {
        Ok(mut view) => {
            let direct = view.host_storage().is_ok()
                && view.shape() == input.shape()
                && (!simd_math::has_kernel::<T>(vector)
                    || view
                        .layout()
                        .is_compact_col_major()
                        .map_err(|err| crate::Error::validation(op, err))?);
            if direct {
                let shape = TinyVec::<[usize; 8]>::from(view.shape());
                let strides = TinyVec::<[isize; 8]>::from(view.strides());
                let offset = view.offset();
                // SAFETY: `map_unary` stores only values returned by `f` or by a kernel that
                // writes every slot of the run it accepts.
                let slots = unsafe { as_overwrite_slots(view.host_storage_mut()?) };
                let mut slots =
                    strided_kernel::StridedViewMut::new(slots, &shape, &strides, offset)
                        .map_err(|err| crate::Error::backend_source(op, err))?;
                return map_unary(
                    op,
                    &mut slots,
                    &typed_view_from_view(op, input)?,
                    f,
                    vector,
                    exec,
                );
            }
            TensorWrite::from_view(T::tensor_view_mut(view))
        }
        Err(out) => out,
    };
    let staged = typed_unary_view_tensor_with_pool(op, buffers, input, f, vector, exec.reborrow())?;
    copy_staged_into(buffers, staged, out, exec)
}

fn unsupported_analytic_dtype_message(dtype: DType) -> String {
    let remedy = matches!(dtype, DType::I32 | DType::I64)
        .then_some("; convert to F64 before this operation");
    format!(
        "CPU backend does not support this operation for {dtype:?}; supported dtypes: F32/F64/C32/C64{}",
        remedy.unwrap_or("")
    )
}

pub(crate) fn require_cpu_capability(
    op_kind: PrimitiveOpKind,
    op: &'static str,
    dtype: DType,
    axis: CapabilityAxis,
) -> crate::Result<()> {
    crate::light_kernel::count_capability_lookup();
    crate::capability::cpu_capability_entry(op_kind, dtype, Some(axis))
        .map(|_| ())
        .ok_or_else(|| {
            tenferro_cpu_basic::unsupported_dtype_or_disabled(
                op,
                dtype,
                unsupported_analytic_dtype_message(dtype),
            )
        })
}

fn strided_view_contains<T>(
    op: &'static str,
    view: &StridedView<'_, T>,
    pred: impl Fn(T) -> bool + Copy + Sync,
    exec: Exec<'_>,
) -> crate::Result<bool>
where
    T: Copy + Send + Sync,
{
    reduce(view, pred, |lhs, rhs| lhs || rhs, false, exec)
        .map_err(|err| crate::Error::backend_source(op, err))
}

fn ensure_nonnegative_integer_exponents<T>(
    op: &'static str,
    rhs: &StridedView<'_, T>,
    exec: Exec<'_>,
) -> crate::Result<()>
where
    T: IntegerPowElem,
{
    if strided_view_contains(op, rhs, |value| value.is_negative_exponent(), exec)? {
        return Err(crate::cpu_negative_integer_exponent(op, T::dtype()));
    }
    Ok(())
}

fn replay_pow_pair<T: PowElem + PoolScalar>(
    op: &'static str,
    out: &mut strided_kernel::StridedViewMut<'_, MaybeUninit<T>>,
    lhs: &StridedView<'_, T>,
    rhs: &StridedView<'_, T>,
    exec: Exec<'_>,
) -> crate::Result<()> {
    zip_map2_into(out, lhs, rhs, |x, y| MaybeUninit::new(x.pow_elem(y)), exec)
        .map_err(|err| crate::Error::backend_source(op, err))
}

fn replay_pow_left<T: PowElem + PoolScalar>(
    op: &'static str,
    out: &mut strided_kernel::StridedViewMut<'_, MaybeUninit<T>>,
    input: &StridedView<'_, T>,
    scalar: T,
    exec: Exec<'_>,
) -> crate::Result<()> {
    map_into(
        out,
        input,
        |x: T| MaybeUninit::new(scalar.pow_elem(x)),
        exec,
    )
    .map_err(|err| crate::Error::backend_source(op, err))
}

fn replay_pow_right<T: PowElem + PoolScalar>(
    op: &'static str,
    out: &mut strided_kernel::StridedViewMut<'_, MaybeUninit<T>>,
    input: &StridedView<'_, T>,
    scalar: T,
    exec: Exec<'_>,
) -> crate::Result<()> {
    map_into(
        out,
        input,
        |x: T| MaybeUninit::new(x.pow_elem(scalar)),
        exec,
    )
    .map_err(|err| crate::Error::backend_source(op, err))
}

fn typed_pow_view_with_pool<T, L, R>(
    op: &'static str,
    buffers: &mut BufferPool,
    lhs: &TypedTensorView<'_, T, L>,
    rhs: &TypedTensorView<'_, T, R>,
    exec: Exec<'_>,
) -> crate::Result<TypedTensor<T>>
where
    T: PowElem + PoolScalar + 'static,
    L: TensorRank,
    R: TensorRank,
{
    let output_shape = if lhs.shape() == rhs.shape() {
        lhs.shape()
    } else if lhs.shape().is_empty() {
        rhs.shape()
    } else if rhs.shape().is_empty() {
        lhs.shape()
    } else {
        return Err(crate::Error::shape_mismatch(
            op,
            lhs.shape().to_vec(),
            rhs.shape().to_vec(),
        ));
    };
    let mut out = PooledUninitOutput::<T>::new(buffers, output_shape)?;
    if lhs.shape() == rhs.shape() {
        replay_pow_pair(
            op,
            &mut out.as_uninit_view_mut()?,
            &typed_view_from_view(op, lhs)?,
            &typed_view_from_view(op, rhs)?,
            exec,
        )?;
    } else if lhs.shape().is_empty() {
        let scalar = typed_view_from_view(op, lhs)?.get(&[]);
        replay_pow_left(
            op,
            &mut out.as_uninit_view_mut()?,
            &typed_view_from_view(op, rhs)?,
            scalar,
            exec,
        )?;
    } else {
        let scalar = typed_view_from_view(op, rhs)?.get(&[]);
        replay_pow_right(
            op,
            &mut out.as_uninit_view_mut()?,
            &typed_view_from_view(op, lhs)?,
            scalar,
            exec,
        )?;
    }
    // SAFETY: the selected map kernel writes every logical destination element.
    Ok(unsafe { out.assume_init_recycled()? })
}

/// Typed read dispatch of the analytic kernels: the table `tenferro_tensor::with_scalar_read!`
/// expands, with one `cfg`-gated arm per dtype so a compiled-out dtype instantiates nothing.
/// A dtype without an arm (compiled out, or outside the operation's set) is refused.
macro_rules! with_analytic_read {
    ($read:expr, float_complex, $op:expr, |$view:ident| $body:block) => {{
        let read = $read;
        let dtype = read.dtype();
        let refuse = || {
            tenferro_cpu_basic::unsupported_dtype_or_disabled(
                $op,
                dtype,
                "backend cpu does not support this operation/dtype",
            )
        };
        match read {
            TensorRead::Tensor(tensor) => match tensor.dtype() {
                #[cfg(feature = "dtype-f32")]
                DType::F32 => {
                    tenferro_tensor::dispatch::scalar_operand::<f32>(tensor, $op, BackendId::Cpu)
                        .and_then(|tensor| {
                            let $view = tensor.as_view();
                            $body
                        })
                }
                #[cfg(feature = "dtype-f64")]
                DType::F64 => {
                    tenferro_tensor::dispatch::scalar_operand::<f64>(tensor, $op, BackendId::Cpu)
                        .and_then(|tensor| {
                            let $view = tensor.as_view();
                            $body
                        })
                }
                #[cfg(feature = "dtype-c32")]
                DType::C32 => tenferro_tensor::dispatch::scalar_operand::<Complex32>(
                    tensor,
                    $op,
                    BackendId::Cpu,
                )
                .and_then(|tensor| {
                    let $view = tensor.as_view();
                    $body
                }),
                #[cfg(feature = "dtype-c64")]
                DType::C64 => tenferro_tensor::dispatch::scalar_operand::<Complex64>(
                    tensor,
                    $op,
                    BackendId::Cpu,
                )
                .and_then(|tensor| {
                    let $view = tensor.as_view();
                    $body
                }),
                _ => Err(refuse()),
            },
            TensorRead::View(view) => match view {
                #[cfg(feature = "dtype-f32")]
                TensorView::F32($view) => $body,
                #[cfg(feature = "dtype-f64")]
                TensorView::F64($view) => $body,
                #[cfg(feature = "dtype-c32")]
                TensorView::C32($view) => $body,
                #[cfg(feature = "dtype-c64")]
                TensorView::C64($view) => $body,
                _ => Err(refuse()),
            },
        }
    }};
    ($read:expr, float_only, $op:expr, |$view:ident| $body:block) => {{
        let read = $read;
        let dtype = read.dtype();
        let refuse = || {
            tenferro_cpu_basic::unsupported_dtype_or_disabled(
                $op,
                dtype,
                "backend cpu does not support this operation/dtype",
            )
        };
        match read {
            TensorRead::Tensor(tensor) => match tensor.dtype() {
                #[cfg(feature = "dtype-f32")]
                DType::F32 => {
                    tenferro_tensor::dispatch::scalar_operand::<f32>(tensor, $op, BackendId::Cpu)
                        .and_then(|tensor| {
                            let $view = tensor.as_view();
                            $body
                        })
                }
                #[cfg(feature = "dtype-f64")]
                DType::F64 => {
                    tenferro_tensor::dispatch::scalar_operand::<f64>(tensor, $op, BackendId::Cpu)
                        .and_then(|tensor| {
                            let $view = tensor.as_view();
                            $body
                        })
                }
                _ => Err(refuse()),
            },
            TensorRead::View(view) => match view {
                #[cfg(feature = "dtype-f32")]
                TensorView::F32($view) => $body,
                #[cfg(feature = "dtype-f64")]
                TensorView::F64($view) => $body,
                _ => Err(refuse()),
            },
        }
    }};
}

macro_rules! define_unary_analytic_dispatch {
    ($dispatch_fn:ident, $dispatch_read_with_pool_fn:ident, $dispatch_read_into_fn:ident, $op_kind:ident, $elem_fn:ident, $vec:expr) => {
        define_unary_analytic_dispatch!(
            $dispatch_fn,
            $dispatch_read_with_pool_fn,
            $dispatch_read_into_fn,
            $op_kind,
            UnaryAnalyticElem::$elem_fn,
            float_complex,
            $vec
        );
    };
    ($dispatch_fn:ident, $dispatch_read_with_pool_fn:ident, $dispatch_read_into_fn:ident, $op_kind:ident, $elem:path, $dtypes:ident, $vec:expr) => {
        #[cfg(test)]
        pub(crate) fn $dispatch_fn(input: &Tensor) -> crate::Result<Tensor> {
            with_test_pool(|buffers| {
                $dispatch_read_with_pool_fn(buffers, TensorRead::from_tensor(input), Exec::serial())
            })
        }

        pub(crate) fn $dispatch_read_with_pool_fn(
            buffers: &mut BufferPool,
            input: TensorRead<'_>,
            exec: Exec<'_>,
        ) -> crate::Result<Tensor> {
            let dtype = input.dtype();
            require_cpu_capability(
                PrimitiveOpKind::$op_kind,
                stringify!($dispatch_fn),
                dtype,
                CapabilityAxis::ReadInputs,
            )?;
            with_analytic_read!(input, $dtypes, stringify!($dispatch_fn), |view| {
                typed_unary_view_tensor_with_pool(
                    stringify!($dispatch_fn),
                    buffers,
                    &view,
                    $elem,
                    $vec,
                    exec,
                )
            })
        }

        pub(crate) fn $dispatch_read_into_fn(
            buffers: &mut BufferPool,
            input: TensorRead<'_>,
            out: TensorWrite<'_>,
            exec: Exec<'_>,
        ) -> crate::Result<()> {
            require_cpu_capability(
                PrimitiveOpKind::$op_kind,
                stringify!($dispatch_fn),
                input.dtype(),
                CapabilityAxis::ReadInputs,
            )?;
            with_analytic_read!(input, $dtypes, stringify!($dispatch_fn), |view| {
                typed_unary_view_into(
                    stringify!($dispatch_fn),
                    buffers,
                    &view,
                    out,
                    $elem,
                    $vec,
                    exec,
                )
            })
        }
    };
}

define_unary_analytic_dispatch!(
    exp,
    exp_read_with_pool,
    exp_read_into_with_pool,
    Exp,
    exp_elem,
    VectorKernel::Exp
);
define_unary_analytic_dispatch!(
    log,
    log_read_with_pool,
    log_read_into_with_pool,
    Log,
    log_elem,
    VectorKernel::Log
);
define_unary_analytic_dispatch!(
    sin,
    sin_read_with_pool,
    sin_read_into_with_pool,
    Sin,
    sin_elem,
    VectorKernel::Sin
);
define_unary_analytic_dispatch!(
    cos,
    cos_read_with_pool,
    cos_read_into_with_pool,
    Cos,
    cos_elem,
    VectorKernel::Cos
);
define_unary_analytic_dispatch!(
    tanh,
    tanh_read_with_pool,
    tanh_read_into_with_pool,
    Tanh,
    tanh_elem,
    VectorKernel::Tanh
);
// `sqrt`/`rsqrt` have no kernel here: the hardware square root is already vectorized by LLVM.
define_unary_analytic_dispatch!(
    sqrt,
    sqrt_read_with_pool,
    sqrt_read_into_with_pool,
    Sqrt,
    sqrt_elem,
    VectorKernel::None
);
define_unary_analytic_dispatch!(
    rsqrt,
    rsqrt_read_with_pool,
    rsqrt_read_into_with_pool,
    Rsqrt,
    rsqrt_elem,
    VectorKernel::None
);
define_unary_analytic_dispatch!(
    expm1,
    expm1_read_with_pool,
    expm1_read_into_with_pool,
    Expm1,
    expm1_elem,
    VectorKernel::Expm1
);
define_unary_analytic_dispatch!(
    log1p,
    log1p_read_with_pool,
    log1p_read_into_with_pool,
    Log1p,
    log1p_elem,
    VectorKernel::Log1p
);
define_unary_analytic_dispatch!(
    erf,
    erf_read_with_pool,
    erf_read_into_with_pool,
    Erf,
    RealAnalyticElem::erf_elem,
    float_only,
    VectorKernel::Erf
);
define_unary_analytic_dispatch!(
    erfc,
    erfc_read_with_pool,
    erfc_read_into_with_pool,
    Erfc,
    RealAnalyticElem::erfc_elem,
    float_only,
    VectorKernel::Erfc
);

const XLOGY_SIMD_CHUNK: usize = 2048;

fn typed_xlogy_view_with_pool<T, L, R>(
    op: &'static str,
    buffers: &mut BufferPool,
    lhs: &TypedTensorView<'_, T, L>,
    rhs: &TypedTensorView<'_, T, R>,
    exec: Exec<'_>,
) -> crate::Result<TypedTensor<T>>
where
    T: RealAnalyticElem + PoolScalar + Send + Sync + 'static,
    L: TensorRank,
    R: TensorRank,
{
    let output_shape = if lhs.shape() == rhs.shape() {
        lhs.shape()
    } else if lhs.shape().is_empty() {
        rhs.shape()
    } else if rhs.shape().is_empty() {
        lhs.shape()
    } else {
        return Err(crate::Error::shape_mismatch(
            op,
            lhs.shape().to_vec(),
            rhs.shape().to_vec(),
        ));
    };
    let mut out = PooledUninitOutput::<T>::new(buffers, output_shape)?;
    if lhs.shape() == rhs.shape() {
        if simd_math::has_xlogy::<T>() {
            if let (Ok(lhs_slice), Ok(rhs_slice)) = (lhs.as_slice(), rhs.as_slice()) {
                let dst = out.as_uninit_slice_mut();
                if !dst.is_empty() {
                    crate::parallel::run_chunks2(
                        dst,
                        lhs_slice,
                        rhs_slice,
                        XLOGY_SIMD_CHUNK.min(dst.len()),
                        |out_chunk, a, b| {
                            let applied = simd_math::apply_xlogy(a, b, out_chunk);
                            debug_assert!(applied, "xlogy SIMD kernel declined equal-length chunk");
                        },
                        exec,
                    );
                }
                // SAFETY: `run_chunks2` initialized every element of `dst` when non-empty.
                return Ok(unsafe { out.assume_init_recycled()? });
            }
        }
        zip_map2_into(
            &mut out.as_uninit_view_mut()?,
            &typed_view_from_view(op, lhs)?,
            &typed_view_from_view(op, rhs)?,
            |x, y| MaybeUninit::new(x.xlogy_elem(y)),
            exec,
        )
        .map_err(|err| crate::Error::backend_source(op, err))?;
    } else if lhs.shape().is_empty() {
        let scalar = typed_view_from_view(op, lhs)?.get(&[]);
        map_into(
            &mut out.as_uninit_view_mut()?,
            &typed_view_from_view(op, rhs)?,
            |y: T| MaybeUninit::new(scalar.xlogy_elem(y)),
            exec,
        )
        .map_err(|err| crate::Error::backend_source(op, err))?;
    } else {
        let scalar = typed_view_from_view(op, rhs)?.get(&[]);
        map_into(
            &mut out.as_uninit_view_mut()?,
            &typed_view_from_view(op, lhs)?,
            |x: T| MaybeUninit::new(x.xlogy_elem(scalar)),
            exec,
        )
        .map_err(|err| crate::Error::backend_source(op, err))?;
    }
    // SAFETY: the selected map kernel writes every logical destination element.
    Ok(unsafe { out.assume_init_recycled()? })
}

pub(crate) fn xlogy_read_with_pool(
    buffers: &mut BufferPool,
    lhs: TensorRead<'_>,
    rhs: TensorRead<'_>,
    exec: Exec<'_>,
) -> crate::Result<Tensor> {
    let lhs_dtype = lhs.dtype();
    let rhs_dtype = rhs.dtype();
    if lhs_dtype != rhs_dtype {
        return Err(tenferro_cpu_basic::dtype_mismatch_or_disabled(
            "xlogy", lhs_dtype, rhs_dtype,
        ));
    }
    require_cpu_capability(
        PrimitiveOpKind::Xlogy,
        "xlogy",
        lhs_dtype,
        CapabilityAxis::ReadInputs,
    )?;
    let (lhs_view, rhs_view) = (read_as_analytic_view(lhs)?, read_as_analytic_view(rhs)?);
    match (lhs_view, rhs_view) {
        #[cfg(feature = "dtype-f32")]
        (AnalyticReadView::F32(a), AnalyticReadView::F32(b)) => Ok(Tensor::from_typed::<f32>(
            typed_xlogy_view_with_pool("xlogy", buffers, &a, &b, exec)?,
        )),
        #[cfg(feature = "dtype-f64")]
        (AnalyticReadView::F64(a), AnalyticReadView::F64(b)) => Ok(Tensor::from_typed::<f64>(
            typed_xlogy_view_with_pool("xlogy", buffers, &a, &b, exec)?,
        )),
        _ => Err(tenferro_cpu_basic::unsupported_dtype_or_disabled(
            "xlogy",
            lhs_dtype,
            "backend cpu does not support this operation/dtype",
        )),
    }
}

#[cfg(test)]
pub(crate) fn pow(lhs: &Tensor, rhs: &Tensor) -> crate::Result<Tensor> {
    with_test_pool(|buffers| pow_with_pool(buffers, lhs, rhs))
}

#[cfg(test)]
pub(crate) fn pow_with_pool(
    buffers: &mut BufferPool,
    lhs: &Tensor,
    rhs: &Tensor,
) -> crate::Result<Tensor> {
    match (lhs.dtype(), rhs.dtype()) {
        #[cfg(feature = "dtype-f32")]
        (DType::F32, DType::F32) => {
            let (a, b) = analytic_pair_operands::<f32>(lhs, rhs)?;
            Ok(Tensor::from_typed::<f32>(typed_pow_with_pool(
                buffers, a, b,
            )?))
        }
        #[cfg(feature = "dtype-f64")]
        (DType::F64, DType::F64) => {
            let (a, b) = analytic_pair_operands::<f64>(lhs, rhs)?;
            Ok(Tensor::from_typed::<f64>(typed_pow_with_pool(
                buffers, a, b,
            )?))
        }
        #[cfg(feature = "dtype-i32")]
        (DType::I32, DType::I32) => {
            let (a, b) = analytic_pair_operands::<i32>(lhs, rhs)?;
            Ok(Tensor::from_typed::<i32>(typed_integer_pow_with_pool(
                buffers, a, b,
            )?))
        }
        #[cfg(feature = "dtype-i64")]
        (DType::I64, DType::I64) => {
            let (a, b) = analytic_pair_operands::<i64>(lhs, rhs)?;
            Ok(Tensor::from_typed::<i64>(typed_integer_pow_with_pool(
                buffers, a, b,
            )?))
        }
        #[cfg(feature = "dtype-c32")]
        (DType::C32, DType::C32) => {
            let (a, b) = analytic_pair_operands::<Complex32>(lhs, rhs)?;
            Ok(Tensor::from_typed::<Complex32>(typed_pow_with_pool(
                buffers, a, b,
            )?))
        }
        #[cfg(feature = "dtype-c64")]
        (DType::C64, DType::C64) => {
            let (a, b) = analytic_pair_operands::<Complex64>(lhs, rhs)?;
            Ok(Tensor::from_typed::<Complex64>(typed_pow_with_pool(
                buffers, a, b,
            )?))
        }
        _ => Err(tenferro_cpu_basic::dtype_mismatch_or_disabled(
            "pow",
            lhs.dtype(),
            rhs.dtype(),
        )),
    }
}
/// The typed operands behind a same-dtype pair, or the refusal a mismatched pair reports.
#[cfg(test)]
fn analytic_pair_operands<'a, T: tenferro_tensor::TensorScalar>(
    lhs: &'a Tensor,
    rhs: &'a Tensor,
) -> crate::Result<(&'a TypedTensor<T>, &'a TypedTensor<T>)> {
    let a = lhs.as_typed::<T>().ok_or_else(|| {
        tenferro_cpu_basic::dtype_mismatch_or_disabled("pow", lhs.dtype(), rhs.dtype())
    })?;
    let b = rhs.as_typed::<T>().ok_or_else(|| {
        tenferro_cpu_basic::dtype_mismatch_or_disabled("pow", lhs.dtype(), rhs.dtype())
    })?;
    Ok((a, b))
}

pub(crate) fn pow_read_with_pool(
    buffers: &mut BufferPool,
    lhs: TensorRead<'_>,
    rhs: TensorRead<'_>,
    exec: Exec<'_>,
) -> crate::Result<Tensor> {
    let lhs_dtype = lhs.dtype();
    let rhs_dtype = rhs.dtype();
    let (lhs_view, rhs_view) = (read_as_analytic_view(lhs)?, read_as_analytic_view(rhs)?);
    match (lhs_view, rhs_view) {
        #[cfg(feature = "dtype-f32")]
        (AnalyticReadView::F32(a), AnalyticReadView::F32(b)) => Ok(Tensor::from_typed::<f32>(
            typed_pow_view_with_pool("pow", buffers, &a, &b, exec)?,
        )),
        #[cfg(feature = "dtype-f64")]
        (AnalyticReadView::F64(a), AnalyticReadView::F64(b)) => Ok(Tensor::from_typed::<f64>(
            typed_pow_view_with_pool("pow", buffers, &a, &b, exec)?,
        )),
        #[cfg(feature = "dtype-i32")]
        (AnalyticReadView::I32(a), AnalyticReadView::I32(b)) => Ok(Tensor::from_typed::<i32>(
            typed_integer_pow_view_with_pool(buffers, &a, &b, exec)?,
        )),
        #[cfg(feature = "dtype-i64")]
        (AnalyticReadView::I64(a), AnalyticReadView::I64(b)) => Ok(Tensor::from_typed::<i64>(
            typed_integer_pow_view_with_pool(buffers, &a, &b, exec)?,
        )),
        #[cfg(feature = "dtype-c32")]
        (AnalyticReadView::C32(a), AnalyticReadView::C32(b)) => {
            Ok(Tensor::from_typed::<Complex32>(typed_pow_view_with_pool(
                "pow", buffers, &a, &b, exec,
            )?))
        }
        #[cfg(feature = "dtype-c64")]
        (AnalyticReadView::C64(a), AnalyticReadView::C64(b)) => {
            Ok(Tensor::from_typed::<Complex64>(typed_pow_view_with_pool(
                "pow", buffers, &a, &b, exec,
            )?))
        }
        _ => Err(tenferro_cpu_basic::dtype_mismatch_or_disabled(
            "pow", lhs_dtype, rhs_dtype,
        )),
    }
}

#[cfg(test)]
fn typed_pow_with_pool<T>(
    buffers: &mut BufferPool,
    lhs: &TypedTensor<T>,
    rhs: &TypedTensor<T>,
) -> crate::Result<TypedTensor<T>>
where
    T: PowElem + PoolScalar,
{
    let output_shape = if lhs.shape() == rhs.shape() {
        lhs.shape()
    } else if lhs.shape().is_empty() {
        rhs.shape()
    } else if rhs.shape().is_empty() {
        lhs.shape()
    } else {
        return Err(crate::Error::shape_mismatch(
            "pow",
            lhs.shape().to_vec(),
            rhs.shape().to_vec(),
        ));
    };
    let mut out = PooledUninitOutput::<T>::new(buffers, output_shape)?;
    if lhs.shape() == rhs.shape() {
        replay_pow_pair(
            "pow",
            &mut out.as_uninit_view_mut()?,
            &typed_view("pow", lhs)?,
            &typed_view("pow", rhs)?,
            Exec::serial(),
        )?;
    } else if lhs.shape().is_empty() {
        let scalar = typed_view("pow", lhs)?.get(&[]);
        replay_pow_left(
            "pow",
            &mut out.as_uninit_view_mut()?,
            &typed_view("pow", rhs)?,
            scalar,
            Exec::serial(),
        )?;
    } else {
        let scalar = typed_view("pow", rhs)?.get(&[]);
        replay_pow_right(
            "pow",
            &mut out.as_uninit_view_mut()?,
            &typed_view("pow", lhs)?,
            scalar,
            Exec::serial(),
        )?;
    }
    // SAFETY: the selected map kernel writes every logical destination element.
    Ok(unsafe { out.assume_init_recycled()? })
}

#[cfg(test)]
fn typed_integer_pow_with_pool<T>(
    buffers: &mut BufferPool,
    lhs: &TypedTensor<T>,
    rhs: &TypedTensor<T>,
) -> crate::Result<TypedTensor<T>>
where
    T: IntegerPowElem,
{
    let rhs_view = typed_view("pow", rhs)?;
    ensure_nonnegative_integer_exponents("pow", &rhs_view, Exec::serial())?;
    typed_pow_with_pool(buffers, lhs, rhs)
}

fn typed_integer_pow_view_with_pool<T, L, R>(
    buffers: &mut BufferPool,
    lhs: &TypedTensorView<'_, T, L>,
    rhs: &TypedTensorView<'_, T, R>,
    mut exec: Exec<'_>,
) -> crate::Result<TypedTensor<T>>
where
    T: IntegerPowElem,
    L: TensorRank,
    R: TensorRank,
{
    let rhs_view = typed_view_from_view("pow", rhs)?;
    ensure_nonnegative_integer_exponents("pow", &rhs_view, exec.reborrow())?;
    typed_pow_view_with_pool("pow", buffers, lhs, rhs, exec)
}
