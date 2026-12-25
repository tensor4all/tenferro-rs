//! Concrete forward bodies of the core registry (`CoreOps`).
//!
//! Each entry reads its operands through `AsView::as_read`, normalizes signed
//! axes once, runs the erased body of `crate::api::body` and re-wraps the result
//! through `CoreRepr`'s checked downcasts for typed inputs.

#![allow(clippy::too_many_arguments)]

use num_complex::Complex64;
use tenferro_tensor::backend::validate_read_into_destination;
use tenferro_tensor::validate::checked_shape_product;
use tenferro_tensor::{
    AsView, CompareDir, Conj, DType, Dest, DestMode, DotGeneralAccumulation, DotGeneralConfig,
    DotGeneralOptions, DynRank, Engine, Error, GatherConfig, PadConfig, Repr, ScatterConfig,
    SliceConfig, Tensor, TensorLayout, TensorRead, TensorViewMut, TensorWrite, TypedTensorViewMut,
    ValidationError,
};

use super::{axes, body};
use crate::{CoreRepr, SelectOperand};

type Res<T> = tenferro_tensor::Result<T>;
type Val<X> = <<X as AsView>::Repr as Repr>::Value;
type Re<X> = <<X as AsView>::Repr as CoreRepr>::Real;
type Bo<X> = <<X as AsView>::Repr as CoreRepr>::Bool;

fn val<X: AsView + ?Sized>(op: &'static str, t: Tensor) -> Res<Val<X>>
where
    X::Repr: CoreRepr,
{
    <X::Repr as CoreRepr>::wrap_value_of(op, t)
}

fn re<X: AsView + ?Sized>(op: &'static str, t: Tensor) -> Res<Re<X>>
where
    X::Repr: CoreRepr,
{
    <X::Repr as CoreRepr>::wrap_real(op, t)
}

fn boolean<X: AsView + ?Sized>(op: &'static str, t: Tensor) -> Res<Bo<X>>
where
    X::Repr: CoreRepr,
{
    <X::Repr as CoreRepr>::wrap_bool(op, t)
}

/// The `Dest` modes the elementwise `_into` forms declare: overwrite only.
/// Rejected before `dest` is touched, so an undeclared mode writes nothing.
fn overwrite_target<W>(op: &'static str, dest: Dest<W>) -> Res<W> {
    if dest.mode() != DestMode::Overwrite {
        return Err(Error::unsupported(
            op,
            format!(
                "destination mode {:?} is not supported; {op} overwrites its destination",
                dest.mode()
            ),
        ));
    }
    Ok(dest.into_target())
}

/// The elementwise `_into` forms do not promote: every operand has the
/// destination's dtype. Checked before dispatch, so a backend whose allocating
/// kernel would promote (a real scalar against a complex one) never writes.
fn same_dtype_as_destination(
    op: &'static str,
    operands: &[&tenferro_tensor::TensorRead<'_>],
    out: &tenferro_tensor::TensorWrite<'_>,
) -> Res<()> {
    for operand in operands {
        if operand.dtype() != out.dtype() {
            return Err(Error::dtype_mismatch(op, out.dtype(), operand.dtype()));
        }
    }
    Ok(())
}

/// Validate a mutable destination view's storage layout before any write.
fn validate_write_view<T: 'static>(op: &'static str, view: &TypedTensorViewMut<'_, T>) -> Res<()> {
    let layout = view.layout();
    let buffer_len = match view.backend_buffer() {
        Some(buffer) => buffer.len(),
        None => view.host_storage()?.len(),
    };
    TensorLayout::<DynRank>::from_parts(
        layout.shape().iter().copied().collect(),
        layout.strides().iter().copied().collect(),
        layout.offset(),
        buffer_len,
    )
    .and_then(|layout| layout.validate_mutable_no_overlap())
    .map_err(|err| Error::validation(op, err))
}

/// Validate and erase an overwrite-only destination for the composite
/// normalization, softmax and indexing families before any provider work.
fn prepare_overwrite_dest<'a, X: AsView + ?Sized>(
    op: &'static str,
    inputs: &[&TensorRead<'_>],
    expected_shape: &[usize],
    expected_dtype: DType,
    dest: Dest<<X::Repr as Repr>::Write<'a>>,
) -> Res<TensorWrite<'a>>
where
    X::Repr: CoreRepr,
{
    let out = <X::Repr as Repr>::erase_write(overwrite_target(op, dest)?);
    out.ensure_writable(op)?;
    if out.dtype() != expected_dtype {
        return Err(Error::dtype_mismatch(op, expected_dtype, out.dtype()));
    }
    if out.shape() != expected_shape {
        return Err(Error::shape_mismatch(
            op,
            expected_shape.to_vec(),
            out.shape().to_vec(),
        ));
    }
    checked_shape_product(op, "shape", out.shape())?;
    if let TensorWrite::View(view) = &out {
        match view {
            TensorViewMut::F32(view) => validate_write_view(op, view)?,
            TensorViewMut::F64(view) => validate_write_view(op, view)?,
            TensorViewMut::I32(view) => validate_write_view(op, view)?,
            TensorViewMut::I64(view) => validate_write_view(op, view)?,
            TensorViewMut::Bool(view) => validate_write_view(op, view)?,
            TensorViewMut::C32(view) => validate_write_view(op, view)?,
            TensorViewMut::C64(view) => validate_write_view(op, view)?,
        }
    }
    let out_read = out.as_read();
    for input in inputs {
        if input.placement() != out_read.placement() {
            return Err(Error::invalid_argument(
                op,
                "placement",
                "tensor inputs must have compatible placement",
            ));
        }
    }
    for input in inputs {
        validate_read_into_destination(op, std::slice::from_ref(*input), &out)?;
    }
    Ok(out)
}

/// Result shape of an XLA-style gather, computed from shapes and configuration
/// before the provider runs so destination metadata can be validated first.
fn gather_result_shape(
    op: &'static str,
    operand_shape: &[usize],
    index_shape: &[usize],
    config: &GatherConfig,
) -> Res<Vec<usize>> {
    let rank = operand_shape.len();
    if config.slice_sizes.len() != rank {
        return Err(Error::rank_mismatch(op, rank, config.slice_sizes.len()));
    }
    if config.index_vector_dim > index_shape.len() {
        return Err(Error::validation(
            op,
            ValidationError::AxisOutOfBounds {
                axis: isize::try_from(config.index_vector_dim).unwrap_or(isize::MAX),
                rank: index_shape.len(),
            },
        ));
    }
    for (operand_dim, &slice_size) in config.slice_sizes.iter().enumerate() {
        if slice_size > operand_shape[operand_dim] {
            return Err(Error::shape_mismatch(
                op,
                vec![operand_shape[operand_dim]],
                vec![slice_size],
            ));
        }
    }
    let window_dims: Vec<usize> = (0..rank)
        .filter(|dim| !config.collapsed_slice_dims.contains(dim))
        .collect();
    if config.offset_dims.len() != window_dims.len() {
        return Err(Error::rank_mismatch(
            op,
            window_dims.len(),
            config.offset_dims.len(),
        ));
    }
    let batch_shape: Vec<usize> = if config.index_vector_dim == index_shape.len() {
        index_shape.to_vec()
    } else {
        index_shape
            .iter()
            .enumerate()
            .filter_map(|(axis, &dim)| (axis != config.index_vector_dim).then_some(dim))
            .collect()
    };
    let out_rank = batch_shape.len() + config.offset_dims.len();
    let mut out_shape = vec![0usize; out_rank];
    let mut mapped = vec![false; out_rank];
    for (offset_axis, &out_axis) in config.offset_dims.iter().enumerate() {
        if out_axis >= out_rank {
            return Err(Error::validation(
                op,
                ValidationError::AxisOutOfBounds {
                    axis: isize::try_from(out_axis).unwrap_or(isize::MAX),
                    rank: out_rank,
                },
            ));
        }
        if mapped[out_axis] {
            return Err(Error::validation(
                op,
                ValidationError::DuplicateAxis {
                    axis: out_axis,
                    role: "offset_dims",
                },
            ));
        }
        mapped[out_axis] = true;
        let operand_dim = window_dims[offset_axis];
        out_shape[out_axis] = config.slice_sizes[operand_dim];
    }
    let mut batch_axis = 0usize;
    for (out_axis, slot) in out_shape.iter_mut().enumerate() {
        if !mapped[out_axis] {
            *slot = batch_shape[batch_axis];
            batch_axis += 1;
        }
    }
    Ok(out_shape)
}

/// Map a concrete contraction destination (`Overwrite`, `Accumulate` or
/// `Scaled`) and operand conjugation flags into the provider accumulation
/// contract, checking shared operand/destination dtypes before any write.
fn contraction_dest<'a, X: AsView + ?Sized>(
    op: &'static str,
    a: &tenferro_tensor::TensorRead<'_>,
    b: &tenferro_tensor::TensorRead<'_>,
    lhs: Conj,
    rhs: Conj,
    dest: Dest<<X::Repr as Repr>::Write<'a>>,
) -> Res<(tenferro_tensor::TensorWrite<'a>, DotGeneralAccumulation)>
where
    X::Repr: CoreRepr,
{
    let (out, accumulation) = dest.into_accumulation(a.dtype(), lhs, rhs)?;
    let out = <X::Repr as Repr>::erase_write(out);
    same_dtype_as_destination(op, &[a, b], &out)?;
    Ok((out, accumulation))
}

macro_rules! binary_into {
    ($($name:ident => $body:ident;)*) => {$(
        pub(crate) fn $name<X: AsView + ?Sized>(
            a: &X,
            b: &impl AsView<Repr = X::Repr>,
            e: &mut dyn Engine,
            dest: Dest<<X::Repr as Repr>::Write<'_>>,
        ) -> Res<()>
        where
            X::Repr: CoreRepr,
        {
            let out = <X::Repr as Repr>::erase_write(overwrite_target(stringify!($name), dest)?);
            let (a, b) = (a.as_read(), b.as_read());
            same_dtype_as_destination(stringify!($name), &[&a, &b], &out)?;
            body::$body(a, b, e, out)
        }
    )*};
}

binary_into! {
    add_into => add_into;
    sub_into => sub_into;
    mul_into => mul_into;
    div_into => div_into;
}

macro_rules! unary_into {
    ($($name:ident => $body:ident;)*) => {$(
        pub(crate) fn $name<X: AsView + ?Sized>(
            a: &X,
            e: &mut dyn Engine,
            dest: Dest<<X::Repr as Repr>::Write<'_>>,
        ) -> Res<()>
        where
            X::Repr: CoreRepr,
        {
            let out = <X::Repr as Repr>::erase_write(overwrite_target(stringify!($name), dest)?);
            let a = a.as_read();
            same_dtype_as_destination(stringify!($name), &[&a], &out)?;
            body::$body(a, e, out)
        }
    )*};
}

unary_into! {
    neg_into => neg_into;
    conj_into => conj_into;
}

pub(crate) fn where_select<X: AsView + ?Sized, Y: SelectOperand<X::Repr> + ?Sized>(
    condition: &X,
    on_true: &Y,
    on_false: &impl AsView<Repr = Y::Repr>,
    e: &mut dyn Engine,
) -> Res<<Y::Repr as Repr>::Value>
where
    X::Repr: CoreRepr,
{
    <Y::Repr as Repr>::wrap_value(body::where_select(
        condition.as_read(),
        on_true.as_read(),
        on_false.as_read(),
        e,
    )?)
}

pub(crate) fn concatenate<X: AsView>(inputs: &[&X], axis: isize, e: &mut dyn Engine) -> Res<Val<X>>
where
    X::Repr: CoreRepr,
{
    // An empty list is reported by the engine (as before #2552).
    let axis = match inputs.first() {
        Some(first) => axes::axis("concatenate", axis, first.as_read().shape().len())?,
        None => 0,
    };
    // Up to four inputs keep their reads on the stack, as the former erased
    // entry passed the caller's slice without allocating.
    let out = match inputs {
        [] => body::concatenate(&[], axis, e)?,
        [a] => body::concatenate(&[a.as_read()], axis, e)?,
        [a, b] => body::concatenate(&[a.as_read(), b.as_read()], axis, e)?,
        [a, b, c] => body::concatenate(&[a.as_read(), b.as_read(), c.as_read()], axis, e)?,
        [a, b, c, d] => body::concatenate(
            &[a.as_read(), b.as_read(), c.as_read(), d.as_read()],
            axis,
            e,
        )?,
        _ => {
            let reads: Vec<_> = inputs.iter().map(|x| x.as_read()).collect();
            body::concatenate(&reads, axis, e)?
        }
    };
    val::<X>("concatenate", out)
}

pub(crate) fn exp<X: AsView + ?Sized>(a: &X, e: &mut dyn Engine) -> Res<Val<X>>
where
    X::Repr: CoreRepr,
{
    val::<X>("exp", body::exp(a.as_read(), e)?)
}

pub(crate) fn neg<X: AsView + ?Sized>(a: &X, e: &mut dyn Engine) -> Res<Val<X>>
where
    X::Repr: CoreRepr,
{
    val::<X>("neg", body::neg(a.as_read(), e)?)
}

pub(crate) fn sign<X: AsView + ?Sized>(a: &X, e: &mut dyn Engine) -> Res<Val<X>>
where
    X::Repr: CoreRepr,
{
    val::<X>("sign", body::sign(a.as_read(), e)?)
}

pub(crate) fn conj<X: AsView + ?Sized>(a: &X, e: &mut dyn Engine) -> Res<Val<X>>
where
    X::Repr: CoreRepr,
{
    val::<X>("conj", body::conj(a.as_read(), e)?)
}

pub(crate) fn log<X: AsView + ?Sized>(a: &X, e: &mut dyn Engine) -> Res<Val<X>>
where
    X::Repr: CoreRepr,
{
    val::<X>("log", body::log(a.as_read(), e)?)
}

pub(crate) fn expm1<X: AsView + ?Sized>(a: &X, e: &mut dyn Engine) -> Res<Val<X>>
where
    X::Repr: CoreRepr,
{
    val::<X>("expm1", body::expm1(a.as_read(), e)?)
}

pub(crate) fn log1p<X: AsView + ?Sized>(a: &X, e: &mut dyn Engine) -> Res<Val<X>>
where
    X::Repr: CoreRepr,
{
    val::<X>("log1p", body::log1p(a.as_read(), e)?)
}

pub(crate) fn erf<X: AsView + ?Sized>(a: &X, e: &mut dyn Engine) -> Res<Val<X>>
where
    X::Repr: CoreRepr,
{
    val::<X>("erf", body::erf(a.as_read(), e)?)
}

pub(crate) fn erfc<X: AsView + ?Sized>(a: &X, e: &mut dyn Engine) -> Res<Val<X>>
where
    X::Repr: CoreRepr,
{
    val::<X>("erfc", body::erfc(a.as_read(), e)?)
}

pub(crate) fn sin<X: AsView + ?Sized>(a: &X, e: &mut dyn Engine) -> Res<Val<X>>
where
    X::Repr: CoreRepr,
{
    val::<X>("sin", body::sin(a.as_read(), e)?)
}

pub(crate) fn cos<X: AsView + ?Sized>(a: &X, e: &mut dyn Engine) -> Res<Val<X>>
where
    X::Repr: CoreRepr,
{
    val::<X>("cos", body::cos(a.as_read(), e)?)
}

pub(crate) fn tanh<X: AsView + ?Sized>(a: &X, e: &mut dyn Engine) -> Res<Val<X>>
where
    X::Repr: CoreRepr,
{
    val::<X>("tanh", body::tanh(a.as_read(), e)?)
}

pub(crate) fn sqrt<X: AsView + ?Sized>(a: &X, e: &mut dyn Engine) -> Res<Val<X>>
where
    X::Repr: CoreRepr,
{
    val::<X>("sqrt", body::sqrt(a.as_read(), e)?)
}

pub(crate) fn rsqrt<X: AsView + ?Sized>(a: &X, e: &mut dyn Engine) -> Res<Val<X>>
where
    X::Repr: CoreRepr,
{
    val::<X>("rsqrt", body::rsqrt(a.as_read(), e)?)
}

pub(crate) fn abs<X: AsView + ?Sized>(a: &X, e: &mut dyn Engine) -> Res<Re<X>>
where
    X::Repr: CoreRepr,
{
    re::<X>("abs", body::abs(a.as_read(), e)?)
}

pub(crate) fn sigmoid<X: AsView + ?Sized>(a: &X, e: &mut dyn Engine) -> Res<Val<X>>
where
    X::Repr: CoreRepr,
{
    val::<X>("sigmoid", body::sigmoid(a.as_read(), e)?)
}

pub(crate) fn silu<X: AsView + ?Sized>(a: &X, e: &mut dyn Engine) -> Res<Val<X>>
where
    X::Repr: CoreRepr,
{
    val::<X>("silu", body::silu(a.as_read(), e)?)
}

pub(crate) fn softplus<X: AsView + ?Sized>(a: &X, e: &mut dyn Engine) -> Res<Val<X>>
where
    X::Repr: CoreRepr,
{
    val::<X>("softplus", body::softplus(a.as_read(), e)?)
}

pub(crate) fn gelu<X: AsView + ?Sized>(a: &X, e: &mut dyn Engine) -> Res<Val<X>>
where
    X::Repr: CoreRepr,
{
    val::<X>("gelu", body::gelu(a.as_read(), e)?)
}

pub(crate) fn gelu_tanh<X: AsView + ?Sized>(a: &X, e: &mut dyn Engine) -> Res<Val<X>>
where
    X::Repr: CoreRepr,
{
    val::<X>("gelu_tanh", body::gelu_tanh(a.as_read(), e)?)
}

pub(crate) fn mul<X: AsView + ?Sized>(
    a: &X,
    b: &impl AsView<Repr = X::Repr>,
    e: &mut dyn Engine,
) -> Res<Val<X>>
where
    X::Repr: CoreRepr,
{
    val::<X>("mul", body::mul(a.as_read(), b.as_read(), e)?)
}

pub(crate) fn sub<X: AsView + ?Sized>(
    a: &X,
    b: &impl AsView<Repr = X::Repr>,
    e: &mut dyn Engine,
) -> Res<Val<X>>
where
    X::Repr: CoreRepr,
{
    val::<X>("sub", body::sub(a.as_read(), b.as_read(), e)?)
}

pub(crate) fn div<X: AsView + ?Sized>(
    a: &X,
    b: &impl AsView<Repr = X::Repr>,
    e: &mut dyn Engine,
) -> Res<Val<X>>
where
    X::Repr: CoreRepr,
{
    val::<X>("div", body::div(a.as_read(), b.as_read(), e)?)
}

pub(crate) fn rem<X: AsView + ?Sized>(
    a: &X,
    b: &impl AsView<Repr = X::Repr>,
    e: &mut dyn Engine,
) -> Res<Val<X>>
where
    X::Repr: CoreRepr,
{
    val::<X>("rem", body::rem(a.as_read(), b.as_read(), e)?)
}

pub(crate) fn pow<X: AsView + ?Sized>(
    a: &X,
    b: &impl AsView<Repr = X::Repr>,
    e: &mut dyn Engine,
) -> Res<Val<X>>
where
    X::Repr: CoreRepr,
{
    val::<X>("pow", body::pow(a.as_read(), b.as_read(), e)?)
}

pub(crate) fn xlogy<X: AsView + ?Sized>(
    a: &X,
    b: &impl AsView<Repr = X::Repr>,
    e: &mut dyn Engine,
) -> Res<Val<X>>
where
    X::Repr: CoreRepr,
{
    val::<X>("xlogy", body::xlogy(a.as_read(), b.as_read(), e)?)
}

pub(crate) fn maximum<X: AsView + ?Sized>(
    a: &X,
    b: &impl AsView<Repr = X::Repr>,
    e: &mut dyn Engine,
) -> Res<Val<X>>
where
    X::Repr: CoreRepr,
{
    val::<X>("maximum", body::maximum(a.as_read(), b.as_read(), e)?)
}

pub(crate) fn minimum<X: AsView + ?Sized>(
    a: &X,
    b: &impl AsView<Repr = X::Repr>,
    e: &mut dyn Engine,
) -> Res<Val<X>>
where
    X::Repr: CoreRepr,
{
    val::<X>("minimum", body::minimum(a.as_read(), b.as_read(), e)?)
}

pub(crate) fn add<X: AsView + ?Sized>(
    a: &X,
    b: &impl AsView<Repr = X::Repr>,
    e: &mut dyn Engine,
) -> Res<Val<X>>
where
    X::Repr: CoreRepr,
{
    val::<X>("add", body::add(a.as_read(), b.as_read(), e)?)
}

pub(crate) fn matmul<X: AsView + ?Sized>(
    a: &X,
    b: &impl AsView<Repr = X::Repr>,
    e: &mut dyn Engine,
) -> Res<Val<X>>
where
    X::Repr: CoreRepr,
{
    val::<X>("matmul", body::matmul(a.as_read(), b.as_read(), e)?)
}

pub(crate) fn matmul_into<X: AsView + ?Sized>(
    a: &X,
    b: &impl AsView<Repr = X::Repr>,
    e: &mut dyn Engine,
    dest: Dest<<X::Repr as Repr>::Write<'_>>,
) -> Res<()>
where
    X::Repr: CoreRepr,
{
    let (a, b) = (a.as_read(), b.as_read());
    let (out, accumulation) =
        contraction_dest::<X>("matmul_into", &a, &b, Conj::No, Conj::No, dest)?;
    body::matmul_into(a, b, e, accumulation, out)
}

pub(crate) fn compare<X: AsView + ?Sized>(
    a: &X,
    b: &impl AsView<Repr = X::Repr>,
    dir: CompareDir,
    e: &mut dyn Engine,
) -> Res<Bo<X>>
where
    X::Repr: CoreRepr,
{
    boolean::<X>("compare", body::compare(a.as_read(), b.as_read(), dir, e)?)
}

pub(crate) fn clamp<X: AsView + ?Sized>(
    a: &X,
    lower: &impl AsView<Repr = X::Repr>,
    upper: &impl AsView<Repr = X::Repr>,
    e: &mut dyn Engine,
) -> Res<Val<X>>
where
    X::Repr: CoreRepr,
{
    val::<X>(
        "clamp",
        body::clamp(a.as_read(), lower.as_read(), upper.as_read(), e)?,
    )
}

pub(crate) fn dot_general<X: AsView + ?Sized>(
    a: &X,
    b: &impl AsView<Repr = X::Repr>,
    config: DotGeneralConfig,
    options: &DotGeneralOptions,
    e: &mut dyn Engine,
) -> Res<Val<X>>
where
    X::Repr: CoreRepr,
{
    val::<X>(
        "dot_general",
        body::dot_general(
            a.as_read(),
            b.as_read(),
            &config,
            options.lhs.is_yes(),
            options.rhs.is_yes(),
            e,
        )?,
    )
}

pub(crate) fn dot_general_into<X: AsView + ?Sized>(
    a: &X,
    b: &impl AsView<Repr = X::Repr>,
    config: DotGeneralConfig,
    options: &DotGeneralOptions,
    e: &mut dyn Engine,
    dest: Dest<<X::Repr as Repr>::Write<'_>>,
) -> Res<()>
where
    X::Repr: CoreRepr,
{
    let (a, b) = (a.as_read(), b.as_read());
    let (out, accumulation) =
        contraction_dest::<X>("dot_general_into", &a, &b, options.lhs, options.rhs, dest)?;
    body::dot_general_into(a, b, &config, accumulation, e, out)
}

pub(crate) fn reduce_sum<X: AsView + ?Sized>(
    a: &X,
    axes: Option<&[isize]>,
    e: &mut dyn Engine,
) -> Res<Val<X>>
where
    X::Repr: CoreRepr,
{
    val::<X>(
        "reduce_sum",
        body::reduce_sum(
            a.as_read(),
            axes::opt_axes("reduce_sum", axes, a.as_read().shape().len())?.as_deref(),
            e,
        )?,
    )
}

pub(crate) fn reduce_max<X: AsView + ?Sized>(
    a: &X,
    axes: Option<&[isize]>,
    e: &mut dyn Engine,
) -> Res<Val<X>>
where
    X::Repr: CoreRepr,
{
    val::<X>(
        "reduce_max",
        body::reduce_max(
            a.as_read(),
            axes::opt_axes("reduce_max", axes, a.as_read().shape().len())?.as_deref(),
            e,
        )?,
    )
}

pub(crate) fn reduce_min<X: AsView + ?Sized>(
    a: &X,
    axes: Option<&[isize]>,
    e: &mut dyn Engine,
) -> Res<Val<X>>
where
    X::Repr: CoreRepr,
{
    val::<X>(
        "reduce_min",
        body::reduce_min(
            a.as_read(),
            axes::opt_axes("reduce_min", axes, a.as_read().shape().len())?.as_deref(),
            e,
        )?,
    )
}

pub(crate) fn reduce_prod<X: AsView + ?Sized>(
    a: &X,
    axes: Option<&[isize]>,
    e: &mut dyn Engine,
) -> Res<Val<X>>
where
    X::Repr: CoreRepr,
{
    val::<X>(
        "reduce_prod",
        body::reduce_prod(
            a.as_read(),
            axes::opt_axes("reduce_prod", axes, a.as_read().shape().len())?.as_deref(),
            e,
        )?,
    )
}

pub(crate) fn reduce_sum_squares<X: AsView + ?Sized>(
    a: &X,
    axes: Option<&[isize]>,
    e: &mut dyn Engine,
) -> Res<Val<X>>
where
    X::Repr: CoreRepr,
{
    val::<X>(
        "reduce_sum_squares",
        body::reduce_sum_squares(
            a.as_read(),
            axes::opt_axes("reduce_sum_squares", axes, a.as_read().shape().len())?.as_deref(),
            e,
        )?,
    )
}

pub(crate) fn reduce_mean<X: AsView + ?Sized>(
    a: &X,
    axes: Option<&[isize]>,
    e: &mut dyn Engine,
) -> Res<Val<X>>
where
    X::Repr: CoreRepr,
{
    val::<X>(
        "reduce_mean",
        body::reduce_mean(
            a.as_read(),
            axes::opt_axes("reduce_mean", axes, a.as_read().shape().len())?.as_deref(),
            e,
        )?,
    )
}

pub(crate) fn reshape<X: AsView + ?Sized>(a: &X, shape: &[usize], e: &mut dyn Engine) -> Res<Val<X>>
where
    X::Repr: CoreRepr,
{
    val::<X>("reshape", body::reshape(a.as_read(), shape, e)?)
}

pub(crate) fn broadcast_in_dim<X: AsView + ?Sized>(
    a: &X,
    shape: &[usize],
    dims: &[usize],
    e: &mut dyn Engine,
) -> Res<Val<X>>
where
    X::Repr: CoreRepr,
{
    val::<X>(
        "broadcast_in_dim",
        body::broadcast_in_dim(a.as_read(), shape, dims, e)?,
    )
}

pub(crate) fn transpose<X: AsView + ?Sized>(
    a: &X,
    perm: &[isize],
    e: &mut dyn Engine,
) -> Res<Val<X>>
where
    X::Repr: CoreRepr,
{
    val::<X>(
        "transpose",
        body::transpose(
            a.as_read(),
            &axes::perm("transpose", perm, a.as_read().shape().len())?,
            e,
        )?,
    )
}

pub(crate) fn reverse<X: AsView + ?Sized>(a: &X, axes: &[isize], e: &mut dyn Engine) -> Res<Val<X>>
where
    X::Repr: CoreRepr,
{
    val::<X>(
        "reverse",
        body::reverse(
            a.as_read(),
            &axes::axes("reverse", axes, a.as_read().shape().len())?,
            e,
        )?,
    )
}

pub(crate) fn tril<X: AsView + ?Sized>(a: &X, k: i64, e: &mut dyn Engine) -> Res<Val<X>>
where
    X::Repr: CoreRepr,
{
    val::<X>("tril", body::tril(a.as_read(), k, e)?)
}

pub(crate) fn triu<X: AsView + ?Sized>(a: &X, k: i64, e: &mut dyn Engine) -> Res<Val<X>>
where
    X::Repr: CoreRepr,
{
    val::<X>("triu", body::triu(a.as_read(), k, e)?)
}

pub(crate) fn extract_diag<X: AsView + ?Sized>(
    a: &X,
    axis_a: isize,
    axis_b: isize,
    e: &mut dyn Engine,
) -> Res<Val<X>>
where
    X::Repr: CoreRepr,
{
    val::<X>(
        "extract_diag",
        body::extract_diag(
            a.as_read(),
            axes::axis("extract_diag", axis_a, a.as_read().shape().len())?,
            axes::axis("extract_diag", axis_b, a.as_read().shape().len())?,
            e,
        )?,
    )
}

pub(crate) fn embed_diag<X: AsView + ?Sized>(
    a: &X,
    axis_a: isize,
    axis_b: isize,
    e: &mut dyn Engine,
) -> Res<Val<X>>
where
    X::Repr: CoreRepr,
{
    val::<X>(
        "embed_diag",
        body::embed_diag(
            a.as_read(),
            axes::axis("embed_diag", axis_a, a.as_read().shape().len())?,
            axes::axis("embed_diag", axis_b, a.as_read().shape().len() + 1)?,
            e,
        )?,
    )
}

pub(crate) fn slice<X: AsView + ?Sized>(
    a: &X,
    config: SliceConfig,
    e: &mut dyn Engine,
) -> Res<Val<X>>
where
    X::Repr: CoreRepr,
{
    val::<X>("slice", body::slice(a.as_read(), &config, e)?)
}

pub(crate) fn pad<X: AsView + ?Sized>(a: &X, config: PadConfig, e: &mut dyn Engine) -> Res<Val<X>>
where
    X::Repr: CoreRepr,
{
    val::<X>("pad", body::pad(a.as_read(), &config, e)?)
}

pub(crate) fn gather<X: AsView + ?Sized>(
    a: &X,
    indices: &impl AsView,
    config: GatherConfig,
    e: &mut dyn Engine,
) -> Res<Val<X>>
where
    X::Repr: CoreRepr,
{
    val::<X>(
        "gather",
        body::gather(a.as_read(), indices.as_read(), &config, e)?,
    )
}

pub(crate) fn gather_into<X: AsView + ?Sized>(
    a: &X,
    indices: &impl AsView,
    config: GatherConfig,
    e: &mut dyn Engine,
    dest: Dest<<X::Repr as Repr>::Write<'_>>,
) -> Res<()>
where
    X::Repr: CoreRepr,
{
    let a = a.as_read();
    let indices = indices.as_read();
    let expected_shape = gather_result_shape("gather", a.shape(), indices.shape(), &config)?;
    let out = prepare_overwrite_dest::<X>(
        "gather_into",
        &[&a, &indices],
        &expected_shape,
        a.dtype(),
        dest,
    )?;
    let result = body::gather(a, indices, &config, e)?;
    e.copy_read_into(TensorRead::from_tensor(&result), out)
}

pub(crate) fn scatter<X: AsView + ?Sized>(
    a: &X,
    indices: &impl AsView,
    updates: &impl AsView,
    config: ScatterConfig,
    e: &mut dyn Engine,
) -> Res<Val<X>>
where
    X::Repr: CoreRepr,
{
    val::<X>(
        "scatter",
        body::scatter(
            a.as_read(),
            indices.as_read(),
            updates.as_read(),
            &config,
            e,
        )?,
    )
}

pub(crate) fn scatter_into<X: AsView + ?Sized>(
    a: &X,
    indices: &impl AsView,
    updates: &impl AsView,
    config: ScatterConfig,
    e: &mut dyn Engine,
    dest: Dest<<X::Repr as Repr>::Write<'_>>,
) -> Res<()>
where
    X::Repr: CoreRepr,
{
    let a = a.as_read();
    let indices = indices.as_read();
    let updates = updates.as_read();
    let expected_shape = a.shape().to_vec();
    let out = prepare_overwrite_dest::<X>(
        "scatter_into",
        &[&a, &indices, &updates],
        &expected_shape,
        a.dtype(),
        dest,
    )?;
    let result = body::scatter(a, indices, updates, &config, e)?;
    e.copy_read_into(TensorRead::from_tensor(&result), out)
}

pub(crate) fn dynamic_slice<X: AsView + ?Sized>(
    a: &X,
    starts: &impl AsView,
    sizes: &[usize],
    e: &mut dyn Engine,
) -> Res<Val<X>>
where
    X::Repr: CoreRepr,
{
    val::<X>(
        "dynamic_slice",
        body::dynamic_slice(a.as_read(), starts.as_read(), sizes, e)?,
    )
}

pub(crate) fn dynamic_slice_into<X: AsView + ?Sized>(
    a: &X,
    starts: &impl AsView,
    sizes: &[usize],
    e: &mut dyn Engine,
    dest: Dest<<X::Repr as Repr>::Write<'_>>,
) -> Res<()>
where
    X::Repr: CoreRepr,
{
    let a = a.as_read();
    let starts = starts.as_read();
    let expected_shape = sizes.to_vec();
    let out = prepare_overwrite_dest::<X>(
        "dynamic_slice_into",
        &[&a, &starts],
        &expected_shape,
        a.dtype(),
        dest,
    )?;
    let result = body::dynamic_slice(a, starts, sizes, e)?;
    e.copy_read_into(TensorRead::from_tensor(&result), out)
}

pub(crate) fn dynamic_update_slice<X: AsView + ?Sized>(
    a: &X,
    update: &impl AsView<Repr = X::Repr>,
    starts: &impl AsView,
    e: &mut dyn Engine,
) -> Res<Val<X>>
where
    X::Repr: CoreRepr,
{
    val::<X>(
        "dynamic_update_slice",
        body::dynamic_update_slice(a.as_read(), update.as_read(), starts.as_read(), e)?,
    )
}

pub(crate) fn dynamic_update_slice_into<X: AsView + ?Sized>(
    a: &X,
    update: &impl AsView<Repr = X::Repr>,
    starts: &impl AsView,
    e: &mut dyn Engine,
    dest: Dest<<X::Repr as Repr>::Write<'_>>,
) -> Res<()>
where
    X::Repr: CoreRepr,
{
    let a = a.as_read();
    let update = update.as_read();
    let starts = starts.as_read();
    let expected_shape = a.shape().to_vec();
    let out = prepare_overwrite_dest::<X>(
        "dynamic_update_slice_into",
        &[&a, &update, &starts],
        &expected_shape,
        a.dtype(),
        dest,
    )?;
    let result = body::dynamic_update_slice(a, update, starts, e)?;
    e.copy_read_into(TensorRead::from_tensor(&result), out)
}

pub(crate) fn convert<X: AsView + ?Sized>(a: &X, to: DType, e: &mut dyn Engine) -> Res<Tensor>
where
    X::Repr: CoreRepr,
{
    body::convert(a.as_read(), to, e)
}

pub(crate) fn cast<X: AsView + ?Sized>(a: &X, to: DType, e: &mut dyn Engine) -> Res<Tensor>
where
    X::Repr: CoreRepr,
{
    body::cast(a.as_read(), to, e)
}

pub(crate) fn scale_real<X: AsView + ?Sized>(a: &X, factor: f64, e: &mut dyn Engine) -> Res<Val<X>>
where
    X::Repr: CoreRepr,
{
    val::<X>("scale_real", body::scale_real(a.as_read(), factor, e)?)
}

pub(crate) fn scale_complex<X: AsView + ?Sized>(
    a: &X,
    factor: Complex64,
    e: &mut dyn Engine,
) -> Res<Val<X>>
where
    X::Repr: CoreRepr,
{
    val::<X>(
        "scale_complex",
        body::scale_complex(a.as_read(), factor, e)?,
    )
}

pub(crate) fn softmax<X: AsView + ?Sized>(a: &X, axis: isize, e: &mut dyn Engine) -> Res<Val<X>>
where
    X::Repr: CoreRepr,
{
    val::<X>(
        "softmax",
        body::softmax(
            a.as_read(),
            axes::axis("softmax", axis, a.as_read().shape().len())?,
            e,
        )?,
    )
}

pub(crate) fn log_softmax<X: AsView + ?Sized>(a: &X, axis: isize, e: &mut dyn Engine) -> Res<Val<X>>
where
    X::Repr: CoreRepr,
{
    val::<X>(
        "log_softmax",
        body::log_softmax(
            a.as_read(),
            axes::axis("log_softmax", axis, a.as_read().shape().len())?,
            e,
        )?,
    )
}

pub(crate) fn masked_softmax<X: AsView + ?Sized>(
    a: &X,
    mask: &impl AsView,
    axis: isize,
    e: &mut dyn Engine,
) -> Res<Val<X>>
where
    X::Repr: CoreRepr,
{
    val::<X>(
        "masked_softmax",
        body::masked_softmax(
            a.as_read(),
            mask.as_read(),
            axes::axis("masked_softmax", axis, a.as_read().shape().len())?,
            e,
        )?,
    )
}

pub(crate) fn masked_log_softmax<X: AsView + ?Sized>(
    a: &X,
    mask: &impl AsView,
    axis: isize,
    e: &mut dyn Engine,
) -> Res<Val<X>>
where
    X::Repr: CoreRepr,
{
    val::<X>(
        "masked_log_softmax",
        body::masked_log_softmax(
            a.as_read(),
            mask.as_read(),
            axes::axis("masked_log_softmax", axis, a.as_read().shape().len())?,
            e,
        )?,
    )
}

macro_rules! softmax_overwrite_into {
    ($($name:ident, $dest_op:literal, $input_op:literal, $body:ident;)*) => {$(
        pub(crate) fn $name<X: AsView + ?Sized>(
            a: &X,
            axis: isize,
            e: &mut dyn Engine,
            dest: Dest<<X::Repr as Repr>::Write<'_>>,
        ) -> Res<()>
        where
            X::Repr: CoreRepr,
        {
            let a = a.as_read();
            let out = prepare_overwrite_dest::<X>(
                $dest_op,
                &[&a],
                a.shape(),
                a.dtype(),
                dest,
            )?;
            let axis = axes::axis($input_op, axis, a.shape().len())?;
            body::$body(a, axis, e, out)
        }
    )*};
}

softmax_overwrite_into! {
    softmax_into, "softmax_into", "softmax", softmax_into;
    log_softmax_into, "log_softmax_into", "log_softmax", log_softmax_into;
}

macro_rules! masked_softmax_overwrite_into {
    ($($name:ident, $dest_op:literal, $input_op:literal, $body:ident;)*) => {$(
        pub(crate) fn $name<X: AsView + ?Sized>(
            a: &X,
            mask: &impl AsView,
            axis: isize,
            e: &mut dyn Engine,
            dest: Dest<<X::Repr as Repr>::Write<'_>>,
        ) -> Res<()>
        where
            X::Repr: CoreRepr,
        {
            let a = a.as_read();
            let mask = mask.as_read();
            let out = prepare_overwrite_dest::<X>(
                $dest_op,
                &[&a, &mask],
                a.shape(),
                a.dtype(),
                dest,
            )?;
            let axis = axes::axis($input_op, axis, a.shape().len())?;
            body::$body(a, mask, axis, e, out)
        }
    )*};
}

masked_softmax_overwrite_into! {
    masked_softmax_into, "masked_softmax_into", "masked_softmax", masked_softmax_into;
    masked_log_softmax_into, "masked_log_softmax_into", "masked_log_softmax", masked_log_softmax_into;
}

macro_rules! norm_overwrite_into {
    ($($name:ident, $dest_op:literal, $input_op:literal, $body:ident;)*) => {$(
        pub(crate) fn $name<X: AsView + ?Sized>(
            a: &X,
            axis: isize,
            weight: Option<&X>,
            bias: Option<&X>,
            eps: f64,
            e: &mut dyn Engine,
            dest: Dest<<X::Repr as Repr>::Write<'_>>,
        ) -> Res<()>
        where
            X::Repr: CoreRepr,
        {
            let a = a.as_read();
            let weight = weight.map(|w| w.as_read());
            let bias = bias.map(|b| b.as_read());
            let mut inputs = [&a, &a, &a];
            let mut count = 1;
            if let Some(weight) = &weight {
                inputs[count] = weight;
                count += 1;
            }
            if let Some(bias) = &bias {
                inputs[count] = bias;
                count += 1;
            }
            let out = prepare_overwrite_dest::<X>(
                $dest_op,
                &inputs[..count],
                a.shape(),
                a.dtype(),
                dest,
            )?;
            let axis = axes::axis($input_op, axis, a.shape().len())?;
            body::$body(a, axis, weight, bias, eps, e, out)
        }
    )*};
}

norm_overwrite_into! {
    layer_norm_into, "layer_norm_into", "layer_norm", layer_norm_into;
    rms_norm_into, "rms_norm_into", "rms_norm", rms_norm_into;
}

pub(crate) fn take_along_axis<X: AsView + ?Sized>(
    a: &X,
    indices: &impl AsView,
    axis: isize,
    e: &mut dyn Engine,
) -> Res<Val<X>>
where
    X::Repr: CoreRepr,
{
    val::<X>(
        "take_along_axis",
        body::take_along_axis(
            a.as_read(),
            indices.as_read(),
            axes::axis("take_along_axis", axis, a.as_read().shape().len())?,
            e,
        )?,
    )
}

pub(crate) fn take_along_axis_into<X: AsView + ?Sized>(
    a: &X,
    indices: &impl AsView,
    axis: isize,
    e: &mut dyn Engine,
    dest: Dest<<X::Repr as Repr>::Write<'_>>,
) -> Res<()>
where
    X::Repr: CoreRepr,
{
    let a = a.as_read();
    let indices = indices.as_read();
    let axis = axes::axis("take_along_axis", axis, a.shape().len())?;
    let expected_shape = crate::composite::take_along_axis_output_shape(
        a.shape(),
        indices.shape(),
        indices.dtype(),
        axis,
    )?;
    let out = prepare_overwrite_dest::<X>(
        "take_along_axis_into",
        &[&a, &indices],
        &expected_shape,
        a.dtype(),
        dest,
    )?;
    let result = body::take_along_axis(a, indices, axis, e)?;
    e.copy_read_into(TensorRead::from_tensor(&result), out)
}

pub(crate) fn layer_norm<X: AsView + ?Sized>(
    a: &X,
    axis: isize,
    weight: Option<&X>,
    bias: Option<&X>,
    eps: f64,
    e: &mut dyn Engine,
) -> Res<Val<X>>
where
    X::Repr: CoreRepr,
{
    val::<X>(
        "layer_norm",
        body::layer_norm(
            a.as_read(),
            axes::axis("layer_norm", axis, a.as_read().shape().len())?,
            weight.map(|w| w.as_read()),
            bias.map(|b| b.as_read()),
            eps,
            e,
        )?,
    )
}

pub(crate) fn rms_norm<X: AsView + ?Sized>(
    a: &X,
    axis: isize,
    weight: Option<&X>,
    bias: Option<&X>,
    eps: f64,
    e: &mut dyn Engine,
) -> Res<Val<X>>
where
    X::Repr: CoreRepr,
{
    val::<X>(
        "rms_norm",
        body::rms_norm(
            a.as_read(),
            axes::axis("rms_norm", axis, a.as_read().shape().len())?,
            weight.map(|w| w.as_read()),
            bias.map(|b| b.as_read()),
            eps,
            e,
        )?,
    )
}

pub(crate) fn reduce_sum_keepdims<X: AsView + ?Sized>(
    a: &X,
    axes: Option<&[isize]>,
    e: &mut dyn Engine,
) -> Res<Val<X>>
where
    X::Repr: CoreRepr,
{
    val::<X>(
        "reduce_sum_keepdims",
        body::reduce_sum_keepdims(a.as_read(), axes, e)?,
    )
}

pub(crate) fn reduce_mean_keepdims<X: AsView + ?Sized>(
    a: &X,
    axes: Option<&[isize]>,
    e: &mut dyn Engine,
) -> Res<Val<X>>
where
    X::Repr: CoreRepr,
{
    val::<X>(
        "reduce_mean_keepdims",
        body::reduce_mean_keepdims(a.as_read(), axes, e)?,
    )
}

pub(crate) fn reduce_max_keepdims<X: AsView + ?Sized>(
    a: &X,
    axes: Option<&[isize]>,
    e: &mut dyn Engine,
) -> Res<Val<X>>
where
    X::Repr: CoreRepr,
{
    val::<X>(
        "reduce_max_keepdims",
        body::reduce_max_keepdims(a.as_read(), axes, e)?,
    )
}

pub(crate) fn reduce_min_keepdims<X: AsView + ?Sized>(
    a: &X,
    axes: Option<&[isize]>,
    e: &mut dyn Engine,
) -> Res<Val<X>>
where
    X::Repr: CoreRepr,
{
    val::<X>(
        "reduce_min_keepdims",
        body::reduce_min_keepdims(a.as_read(), axes, e)?,
    )
}

pub(crate) fn reduce_prod_keepdims<X: AsView + ?Sized>(
    a: &X,
    axes: Option<&[isize]>,
    e: &mut dyn Engine,
) -> Res<Val<X>>
where
    X::Repr: CoreRepr,
{
    val::<X>(
        "reduce_prod_keepdims",
        body::reduce_prod_keepdims(a.as_read(), axes, e)?,
    )
}

pub(crate) fn expand_dims<X: AsView + ?Sized>(
    a: &X,
    axes: &[isize],
    e: &mut dyn Engine,
) -> Res<Val<X>>
where
    X::Repr: CoreRepr,
{
    val::<X>("expand_dims", body::expand_dims(a.as_read(), axes, e)?)
}

pub(crate) fn squeeze<X: AsView + ?Sized>(a: &X, axes: &[isize], e: &mut dyn Engine) -> Res<Val<X>>
where
    X::Repr: CoreRepr,
{
    val::<X>("squeeze", body::squeeze(a.as_read(), axes, e)?)
}

pub(crate) fn moveaxis<X: AsView + ?Sized>(
    a: &X,
    source: &[isize],
    destination: &[isize],
    e: &mut dyn Engine,
) -> Res<Val<X>>
where
    X::Repr: CoreRepr,
{
    val::<X>(
        "moveaxis",
        body::moveaxis(a.as_read(), source, destination, e)?,
    )
}

pub(crate) fn zeros_like<X: AsView + ?Sized>(a: &X, e: &mut dyn Engine) -> Res<Val<X>>
where
    X::Repr: CoreRepr,
{
    val::<X>("zeros_like", body::zeros_like(a.as_read(), e)?)
}

pub(crate) fn ones_like<X: AsView + ?Sized>(a: &X, e: &mut dyn Engine) -> Res<Val<X>>
where
    X::Repr: CoreRepr,
{
    val::<X>("ones_like", body::ones_like(a.as_read(), e)?)
}
