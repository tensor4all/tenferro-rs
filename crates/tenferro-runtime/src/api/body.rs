//! The dtype-erased bodies of the core grammar.
//!
//! Every body reads its operands through [`TensorRead`] and runs the same
//! engine `*_read` entries the former typed surface ran, so owned, borrowed,
//! strided and typed inputs reach one implementation. Axes arrive normalized.

use num_complex::Complex64;
use tenferro_ops::broadcast::{broadcast_error_to_validation, broadcast_shape, broadcast_shapes};
use tenferro_tensor::backend::{validate_read_into_destination, NormRowParams};
use tenferro_tensor::validate::matmul_config_for_shapes;
use tenferro_tensor::{
    ActivationOp, CompareDir, DType, DotGeneralAccumulation, DotGeneralConfig, Engine, Error,
    GatherConfig, PadConfig, Result, ScalarBinaryOp, ScalarOperandSide, ScatterConfig, SliceConfig,
    Tensor, TensorRead, TensorWrite,
};

use crate::composite;
use crate::composite::array_api;
use crate::composite::session::{run_session_composite, SessionValue};
use crate::typed_tensor::{broadcast_to_in_read, ReadInput};

type R<'a> = TensorRead<'a>;

fn input(a: R<'_>) -> SessionValue<'_> {
    SessionValue::borrowed(a)
}

fn all_axes(rank: usize, axes: Option<&[usize]>) -> std::borrow::Cow<'_, [usize]> {
    crate::tensor::all_axes_if_none(rank, axes)
}

fn broadcast_error(err: tenferro_ops::broadcast::BroadcastError) -> Error {
    Error::validation("broadcast", broadcast_error_to_validation(err))
}

fn binary_in<'a>(
    lhs: R<'a>,
    rhs: R<'a>,
    e: &mut dyn Engine,
) -> Result<(ReadInput<'a>, ReadInput<'a>)> {
    let shape = broadcast_shape(lhs.shape(), rhs.shape()).map_err(broadcast_error)?;
    Ok((
        broadcast_to_in_read(lhs, &shape, e)?,
        broadcast_to_in_read(rhs, &shape, e)?,
    ))
}

fn ternary_in<'a>(
    first: R<'a>,
    second: R<'a>,
    third: R<'a>,
    e: &mut dyn Engine,
) -> Result<(ReadInput<'a>, ReadInput<'a>, ReadInput<'a>)> {
    let shape = broadcast_shapes([first.shape(), second.shape(), third.shape()])
        .map_err(broadcast_error)?;
    Ok((
        broadcast_to_in_read(first, &shape, e)?,
        broadcast_to_in_read(second, &shape, e)?,
        broadcast_to_in_read(third, &shape, e)?,
    ))
}

macro_rules! unary {
    ($($name:ident => $read:ident;)*) => {$(
        pub(crate) fn $name(a: R<'_>, e: &mut dyn Engine) -> Result<Tensor> {
            e.$read(a)
        }
    )*};
}

unary! {
    exp => exp_read;
    neg => neg_read;
    abs => abs_read;
    sign => sign_read;
    conj => conj_read;
    log => log_read;
    expm1 => expm1_read;
    log1p => log1p_read;
    erf => erf_read;
    erfc => erfc_read;
    sin => sin_read;
    cos => cos_read;
    tanh => tanh_read;
    sqrt => sqrt_read;
    rsqrt => rsqrt_read;
}

macro_rules! binary {
    ($($name:ident => $read:ident;)*) => {$(
        pub(crate) fn $name(a: R<'_>, b: R<'_>, e: &mut dyn Engine) -> Result<Tensor> {
            let (lhs, rhs) = binary_in(a, b, e)?;
            e.$read(lhs.tensor_read(), rhs.tensor_read())
        }
    )*};
}

binary! {
    add => add_read;
    mul => mul_read;
    sub => sub_read;
    div => div_read;
    rem => rem_read;
    pow => pow_read;
    xlogy => xlogy_read;
    maximum => maximum_read;
    minimum => minimum_read;
}

macro_rules! binary_into {
    ($($name:ident => $hook:ident;)*) => {$(
        pub(crate) fn $name(a: R<'_>, b: R<'_>, e: &mut dyn Engine, out: TensorWrite<'_>) -> Result<()> {
            let (lhs, rhs) = binary_in(a, b, e)?;
            e.$hook(lhs.tensor_read(), rhs.tensor_read(), out)
        }
    )*};
}

binary_into! {
    add_into => add_read_into;
    sub_into => sub_read_into;
    mul_into => mul_read_into;
    div_into => div_read_into;
}

pub(crate) fn neg_into(a: R<'_>, e: &mut dyn Engine, out: TensorWrite<'_>) -> Result<()> {
    e.neg_read_into(a, out)
}

pub(crate) fn conj_into(a: R<'_>, e: &mut dyn Engine, out: TensorWrite<'_>) -> Result<()> {
    // Conjugation is declared for f32, f64, Complex32 and Complex64. It is the
    // identity on the two real dtypes (the allocating `conj` returns the value
    // unchanged there, and a backend need not declare a real conjugation kernel);
    // any other dtype is refused before the destination is touched.
    match a.dtype() {
        DType::C32 | DType::C64 => e.conj_read_into(a, out),
        DType::F32 | DType::F64 => e.copy_read_into(a, out),
        other => Err(Error::unsupported(
            "conj_into",
            format!("conjugation is not defined for {other:?}"),
        )),
    }
}

pub(crate) fn compare(a: R<'_>, b: R<'_>, dir: CompareDir, e: &mut dyn Engine) -> Result<Tensor> {
    let (lhs, rhs) = binary_in(a, b, e)?;
    e.compare_read(lhs.tensor_read(), rhs.tensor_read(), &dir)
}

pub(crate) fn clamp(a: R<'_>, lower: R<'_>, upper: R<'_>, e: &mut dyn Engine) -> Result<Tensor> {
    let (input, lower, upper) = ternary_in(a, lower, upper, e)?;
    e.clamp_read(
        input.tensor_read(),
        lower.tensor_read(),
        upper.tensor_read(),
    )
}

pub(crate) fn where_select(
    condition: R<'_>,
    on_true: R<'_>,
    on_false: R<'_>,
    e: &mut dyn Engine,
) -> Result<Tensor> {
    let (condition, on_true, on_false) = ternary_in(condition, on_true, on_false, e)?;
    e.select_read(
        condition.tensor_read(),
        on_true.tensor_read(),
        on_false.tensor_read(),
    )
}

pub(crate) fn matmul(a: R<'_>, b: R<'_>, e: &mut dyn Engine) -> Result<Tensor> {
    let config = matmul_config_for_shapes("matmul", a.shape(), b.shape())?;
    e.dot_general_read(a, b, &config)
}

pub(crate) fn matmul_into(
    a: R<'_>,
    b: R<'_>,
    e: &mut dyn Engine,
    accumulation: DotGeneralAccumulation,
    out: TensorWrite<'_>,
) -> Result<()> {
    let config = matmul_config_for_shapes("matmul_into", a.shape(), b.shape())?;
    dot_general_into_with_op("matmul_into", a, b, &config, accumulation, e, out)
}

pub(crate) fn dot_general(
    a: R<'_>,
    b: R<'_>,
    config: &DotGeneralConfig,
    lhs_conj: bool,
    rhs_conj: bool,
    e: &mut dyn Engine,
) -> Result<Tensor> {
    if lhs_conj || rhs_conj {
        e.dot_general_with_conj_read(a, b, config, lhs_conj, rhs_conj)
    } else {
        e.dot_general_read(a, b, config)
    }
}

pub(crate) fn dot_general_into(
    a: R<'_>,
    b: R<'_>,
    config: &DotGeneralConfig,
    accumulation: DotGeneralAccumulation,
    e: &mut dyn Engine,
    out: TensorWrite<'_>,
) -> Result<()> {
    dot_general_into_with_op("dot_general_into", a, b, config, accumulation, e, out)
}

fn dot_general_into_with_op(
    op: &'static str,
    a: R<'_>,
    b: R<'_>,
    config: &DotGeneralConfig,
    accumulation: DotGeneralAccumulation,
    e: &mut dyn Engine,
    out: TensorWrite<'_>,
) -> Result<()> {
    validate_read_into_destination(op, &[a.clone(), b.clone()], &out)?;
    e.dot_general_read_into_accum(a, b, config, accumulation, out)
}

pub(crate) fn reshape(a: R<'_>, shape: &[usize], e: &mut dyn Engine) -> Result<Tensor> {
    e.reshape_read(a, shape)
}

pub(crate) fn transpose(a: R<'_>, perm: &[usize], e: &mut dyn Engine) -> Result<Tensor> {
    e.transpose_read(a, perm)
}

pub(crate) fn broadcast_in_dim(
    a: R<'_>,
    shape: &[usize],
    dims: &[usize],
    e: &mut dyn Engine,
) -> Result<Tensor> {
    e.broadcast_in_dim_read(a, shape, dims)
}

macro_rules! reduction {
    ($($name:ident => $read:ident;)*) => {$(
        pub(crate) fn $name(a: R<'_>, axes: Option<&[usize]>, e: &mut dyn Engine) -> Result<Tensor> {
            let axes = all_axes(a.shape().len(), axes);
            e.$read(a, &axes)
        }
    )*};
}

reduction! {
    reduce_sum => reduce_sum_read;
    reduce_max => reduce_max_read;
    reduce_min => reduce_min_read;
    reduce_prod => reduce_prod_read;
    reduce_sum_squares => reduce_sum_squares_read;
}

pub(crate) fn reduce_mean(a: R<'_>, axes: Option<&[usize]>, e: &mut dyn Engine) -> Result<Tensor> {
    run_session_composite(e, |ops| composite::reduce_mean(ops, &input(a), axes))
}

pub(crate) fn convert(a: R<'_>, to: DType, e: &mut dyn Engine) -> Result<Tensor> {
    e.convert_read(a, to)
}

pub(crate) fn cast(a: R<'_>, to: DType, e: &mut dyn Engine) -> Result<Tensor> {
    e.cast_read(a, to)
}

pub(crate) fn scale_real(a: R<'_>, factor: f64, e: &mut dyn Engine) -> Result<Tensor> {
    let scalar = crate::scale::real_scale_scalar(a.dtype(), factor)?;
    scale_by_scalar(a, scalar, e)
}

pub(crate) fn scale_complex(a: R<'_>, factor: Complex64, e: &mut dyn Engine) -> Result<Tensor> {
    let scalar = crate::scale::complex_scale_scalar(a.dtype(), factor)?;
    scale_by_scalar(a, scalar, e)
}

/// `a * scalar` for the rank-0 host `scalar` a scale factor converts to.
///
/// A float or complex factor goes to the engine as a host scalar
/// ([`Engine::binary_scalar_read`]), so a device engine that keeps its scalars
/// resident does not upload it per call (#2701). An integer or `Bool` factor is
/// uploaded and multiplied as before.
fn scale_by_scalar(a: R<'_>, scalar: Tensor, e: &mut dyn Engine) -> Result<Tensor> {
    if let Some(host) = crate::scale::contraction_scalar(&scalar)? {
        return e.binary_scalar_read(ScalarBinaryOp::Multiply, a, host, ScalarOperandSide::Right);
    }
    let scalar = e.upload_host_tensor(TensorRead::from_tensor(&scalar))?;
    mul(a, TensorRead::from_tensor(&scalar), e)
}

macro_rules! activation {
    ($($name:ident => $op:ident;)*) => {$(
        /// The activation as one semantic op: the backend's per-op kernel, the same
        /// implementation eager and traced programs reach.
        pub(crate) fn $name(a: R<'_>, e: &mut dyn Engine) -> Result<Tensor> {
            composite::require_activation_dtype(ActivationOp::$op, a.dtype())?;
            e.activation_read(ActivationOp::$op, a)
        }
    )*};
}

activation! {
    sigmoid => Sigmoid;
    silu => Silu;
    softplus => Softplus;
    gelu => Gelu;
    gelu_tanh => GeluTanh;
}

pub(crate) fn softmax(a: R<'_>, axis: usize, e: &mut dyn Engine) -> Result<Tensor> {
    composite::softmax_row_read(e, a, None, axis, false)
}

pub(crate) fn log_softmax(a: R<'_>, axis: usize, e: &mut dyn Engine) -> Result<Tensor> {
    composite::softmax_row_read(e, a, None, axis, true)
}

pub(crate) fn masked_softmax(
    a: R<'_>,
    mask: R<'_>,
    axis: usize,
    e: &mut dyn Engine,
) -> Result<Tensor> {
    composite::softmax_row_read(e, a, Some(mask), axis, false)
}

pub(crate) fn masked_log_softmax(
    a: R<'_>,
    mask: R<'_>,
    axis: usize,
    e: &mut dyn Engine,
) -> Result<Tensor> {
    composite::softmax_row_read(e, a, Some(mask), axis, true)
}

pub(crate) fn layer_norm(
    a: R<'_>,
    axis: usize,
    weight: Option<R<'_>>,
    bias: Option<R<'_>>,
    eps: f64,
    e: &mut dyn Engine,
) -> Result<Tensor> {
    norm(a, axis, weight, bias, eps, true, e)
}

pub(crate) fn rms_norm(
    a: R<'_>,
    axis: usize,
    weight: Option<R<'_>>,
    bias: Option<R<'_>>,
    eps: f64,
    e: &mut dyn Engine,
) -> Result<Tensor> {
    norm(a, axis, weight, bias, eps, false, e)
}

fn norm(
    a: R<'_>,
    axis: usize,
    weight: Option<R<'_>>,
    bias: Option<R<'_>>,
    eps: f64,
    center: bool,
    e: &mut dyn Engine,
) -> Result<Tensor> {
    let params = NormRowParams {
        axis,
        eps,
        center,
        emit_stats: false,
    };
    Ok(composite::norm_row_read(e, a, weight, bias, params)?.output)
}

pub(crate) fn softmax_into(
    a: R<'_>,
    axis: usize,
    e: &mut dyn Engine,
    out: TensorWrite<'_>,
) -> Result<()> {
    let result = softmax(a, axis, e)?;
    e.copy_read_into(TensorRead::from_tensor(&result), out)
}

pub(crate) fn log_softmax_into(
    a: R<'_>,
    axis: usize,
    e: &mut dyn Engine,
    out: TensorWrite<'_>,
) -> Result<()> {
    let result = log_softmax(a, axis, e)?;
    e.copy_read_into(TensorRead::from_tensor(&result), out)
}

pub(crate) fn masked_softmax_into(
    a: R<'_>,
    mask: R<'_>,
    axis: usize,
    e: &mut dyn Engine,
    out: TensorWrite<'_>,
) -> Result<()> {
    let result = masked_softmax(a, mask, axis, e)?;
    e.copy_read_into(TensorRead::from_tensor(&result), out)
}

pub(crate) fn masked_log_softmax_into(
    a: R<'_>,
    mask: R<'_>,
    axis: usize,
    e: &mut dyn Engine,
    out: TensorWrite<'_>,
) -> Result<()> {
    let result = masked_log_softmax(a, mask, axis, e)?;
    e.copy_read_into(TensorRead::from_tensor(&result), out)
}

pub(crate) fn layer_norm_into(
    a: R<'_>,
    axis: usize,
    weight: Option<R<'_>>,
    bias: Option<R<'_>>,
    eps: f64,
    e: &mut dyn Engine,
    out: TensorWrite<'_>,
) -> Result<()> {
    let result = layer_norm(a, axis, weight, bias, eps, e)?;
    e.copy_read_into(TensorRead::from_tensor(&result), out)
}

pub(crate) fn rms_norm_into(
    a: R<'_>,
    axis: usize,
    weight: Option<R<'_>>,
    bias: Option<R<'_>>,
    eps: f64,
    e: &mut dyn Engine,
    out: TensorWrite<'_>,
) -> Result<()> {
    let result = rms_norm(a, axis, weight, bias, eps, e)?;
    e.copy_read_into(TensorRead::from_tensor(&result), out)
}

pub(crate) fn take_along_axis(
    a: R<'_>,
    indices: R<'_>,
    axis: usize,
    e: &mut dyn Engine,
) -> Result<Tensor> {
    let indices = input(indices);
    run_session_composite(e, |ops| {
        composite::take_along_axis(ops, &input(a), &indices, axis)
    })
}

pub(crate) fn gather(
    a: R<'_>,
    indices: R<'_>,
    config: &GatherConfig,
    e: &mut dyn Engine,
) -> Result<Tensor> {
    e.gather_read(a, indices, config)
}

pub(crate) fn scatter(
    a: R<'_>,
    indices: R<'_>,
    updates: R<'_>,
    config: &ScatterConfig,
    e: &mut dyn Engine,
) -> Result<Tensor> {
    e.scatter_read(a, indices, updates, config)
}

pub(crate) fn slice(a: R<'_>, config: &SliceConfig, e: &mut dyn Engine) -> Result<Tensor> {
    e.slice_read(a, config)
}

pub(crate) fn dynamic_slice(
    a: R<'_>,
    starts: R<'_>,
    sizes: &[usize],
    e: &mut dyn Engine,
) -> Result<Tensor> {
    e.dynamic_slice_read(a, starts, sizes)
}

pub(crate) fn dynamic_update_slice(
    a: R<'_>,
    update: R<'_>,
    starts: R<'_>,
    e: &mut dyn Engine,
) -> Result<Tensor> {
    e.dynamic_update_slice_read(a, update, starts)
}

pub(crate) fn pad(a: R<'_>, config: &PadConfig, e: &mut dyn Engine) -> Result<Tensor> {
    e.pad_read(a, config)
}

pub(crate) fn concatenate(inputs: &[R<'_>], axis: usize, e: &mut dyn Engine) -> Result<Tensor> {
    e.concatenate_read(inputs, axis)
}

pub(crate) fn reverse(a: R<'_>, axes: &[usize], e: &mut dyn Engine) -> Result<Tensor> {
    e.reverse_read(a, axes)
}

pub(crate) fn tril(a: R<'_>, k: i64, e: &mut dyn Engine) -> Result<Tensor> {
    e.tril_read(a, k)
}

pub(crate) fn triu(a: R<'_>, k: i64, e: &mut dyn Engine) -> Result<Tensor> {
    e.triu_read(a, k)
}

pub(crate) fn extract_diag(
    a: R<'_>,
    axis_a: usize,
    axis_b: usize,
    e: &mut dyn Engine,
) -> Result<Tensor> {
    e.extract_diagonal_read(a, axis_a, axis_b)
}

pub(crate) fn embed_diag(
    a: R<'_>,
    axis_a: usize,
    axis_b: usize,
    e: &mut dyn Engine,
) -> Result<Tensor> {
    e.embed_diagonal_read(a, axis_a, axis_b)
}

type Reduction = fn(R<'_>, Option<&[usize]>, &mut dyn Engine) -> Result<Tensor>;

/// Run `reduce`, then restore each reduced axis with length 1.
fn keepdims(
    op: &'static str,
    a: R<'_>,
    axes: Option<&[isize]>,
    reduce: Reduction,
    e: &mut dyn Engine,
) -> Result<Tensor> {
    let shape = array_api::keepdims_shape(op, a.shape(), axes)?;
    let axes = crate::api::axes::opt_axes(op, axes, a.shape().len())?;
    let reduced = reduce(a, axes.as_deref(), e)?;
    reshape(TensorRead::from_tensor(&reduced), &shape, e)
}

pub(crate) fn reduce_sum_keepdims(
    a: R<'_>,
    axes: Option<&[isize]>,
    e: &mut dyn Engine,
) -> Result<Tensor> {
    keepdims("reduce_sum_keepdims", a, axes, reduce_sum, e)
}

pub(crate) fn reduce_mean_keepdims(
    a: R<'_>,
    axes: Option<&[isize]>,
    e: &mut dyn Engine,
) -> Result<Tensor> {
    keepdims("reduce_mean_keepdims", a, axes, reduce_mean, e)
}

pub(crate) fn reduce_max_keepdims(
    a: R<'_>,
    axes: Option<&[isize]>,
    e: &mut dyn Engine,
) -> Result<Tensor> {
    keepdims("reduce_max_keepdims", a, axes, reduce_max, e)
}

pub(crate) fn reduce_min_keepdims(
    a: R<'_>,
    axes: Option<&[isize]>,
    e: &mut dyn Engine,
) -> Result<Tensor> {
    keepdims("reduce_min_keepdims", a, axes, reduce_min, e)
}

pub(crate) fn reduce_prod_keepdims(
    a: R<'_>,
    axes: Option<&[isize]>,
    e: &mut dyn Engine,
) -> Result<Tensor> {
    keepdims("reduce_prod_keepdims", a, axes, reduce_prod, e)
}

pub(crate) fn expand_dims(a: R<'_>, axes: &[isize], e: &mut dyn Engine) -> Result<Tensor> {
    let shape = array_api::expand_dims_shape(a.shape(), axes)?;
    reshape(a, &shape, e)
}

pub(crate) fn squeeze(a: R<'_>, axes: &[isize], e: &mut dyn Engine) -> Result<Tensor> {
    let shape = array_api::squeeze_shape(a.shape(), axes)?;
    reshape(a, &shape, e)
}

pub(crate) fn moveaxis(
    a: R<'_>,
    source: &[isize],
    destination: &[isize],
    e: &mut dyn Engine,
) -> Result<Tensor> {
    let perm = array_api::moveaxis_perm(a.shape().len(), source, destination)?;
    let perm = crate::api::axes::perm("moveaxis", &perm, a.shape().len())?;
    transpose(a, &perm, e)
}

fn full_like(a: R<'_>, value: f64, e: &mut dyn Engine) -> Result<Tensor> {
    let dtype = a.dtype();
    let shape = a.shape();
    if matches!(dtype, DType::F32 | DType::F64 | DType::C32 | DType::C64) {
        let scalar = tenferro_tensor::ContractionScalar::from_f64(dtype, value)?;
        return e.fill_scalar(shape, scalar);
    }
    let scalar = Tensor::full(dtype, [0_usize; 0], value)?;
    let device = e.upload_host_tensor(TensorRead::from_tensor(&scalar))?;
    if shape.is_empty() {
        return Ok(device);
    }
    e.broadcast_in_dim_read(TensorRead::from_tensor(&device), shape, &[])
}

pub(crate) fn zeros_like(a: R<'_>, e: &mut dyn Engine) -> Result<Tensor> {
    full_like(a, 0.0, e)
}

pub(crate) fn ones_like(a: R<'_>, e: &mut dyn Engine) -> Result<Tensor> {
    full_like(a, 1.0, e)
}
