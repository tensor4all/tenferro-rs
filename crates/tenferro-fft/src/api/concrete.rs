//! Concrete forward bodies of the registry (`FftOps`).
//!
//! Every entry is generic over the input adapter and runs one dtype-erased
//! body over [`TensorRead`]. A one-axis transform of an operand that is
//! exactly an owned [`Tensor`] takes the owned route (`FftBackend::execute_fft`);
//! any other operand takes the borrowed route (`FftBackend::execute_fft_read`).
//! These are the routes of the former owned and borrowed concrete entries, so
//! results are bit-identical to them. The N-dimensional transforms run the
//! same multi-axis route as [`FftExecutor`](crate::FftExecutor), with a
//! one-entry plan cache owned by the call.

use std::num::NonZeroUsize;

use tenferro_tensor::{AsView, DType, Engine, Tensor, TensorRead};

use super::repr::FftRepr;
use crate::options::{DhtOptions, DhtnOptions, FftOptions, FftnOptions, R2rOptions, R2rnOptions};
use crate::{
    concrete_dht_spec, concrete_fft_operation, concrete_fft_spec, concrete_ifft_operation,
    concrete_irfft_operation, concrete_r2r_spec, concrete_rfft_operation, execute_concrete_fft_op,
    execute_concrete_fft_read_op, execute_fft_op, validated_dht_op, validated_fft_op,
    validated_r2r_op, with_fft_exec_session, FftExecutionCache, FftOperation, FftPlanCache,
};

type Res<T> = tenferro_tensor::Result<T>;
type Cx<X> = <<X as AsView>::Repr as FftRepr>::Complex;
type Re<X> = <<X as AsView>::Repr as FftRepr>::Real;
type Val<X> = <<X as AsView>::Repr as tenferro_tensor::Repr>::Value;
type OperationOf = fn(&'static str, DType) -> Res<FftOperation>;

/// One-axis transform: owned route for an owned tensor, borrowed route
/// otherwise (the former owned and borrowed concrete bodies).
pub(crate) fn one_axis(
    a: TensorRead<'_>,
    op: &'static str,
    operation_of: OperationOf,
    o: &FftOptions,
    e: &mut dyn Engine,
) -> Res<Tensor> {
    match a.as_tensor() {
        Some(t) => {
            let spec = concrete_fft_spec(
                op,
                operation_of(op, t.dtype())?,
                t.dtype(),
                t.shape(),
                o.n,
                o.axis,
                o.norm,
            )?;
            with_fft_exec_session(e, op, |backend| execute_concrete_fft_op(t, &spec, backend))
        }
        None => with_fft_exec_session(e, op, |backend| {
            execute_concrete_fft_read_op(
                &a,
                operation_of(op, a.dtype())?,
                op,
                o.n,
                o.axis,
                o.norm,
                backend,
            )
        }),
    }
}

/// Multi-axis transform over the axes `o` resolves for this input.
pub(crate) fn n_axes(
    a: TensorRead<'_>,
    op: &'static str,
    operation_of: OperationOf,
    o: &FftnOptions,
    e: &mut dyn Engine,
) -> Res<Tensor> {
    let rank = a.shape().len();
    let axes = o.resolved_axes(rank);
    let fft_op = validated_fft_op(
        op,
        operation_of(op, a.dtype())?,
        Some(a.dtype()),
        rank,
        Some(a.shape()),
        o.shape.as_deref(),
        "shape",
        &axes,
        o.norm,
    )?;
    with_fft_exec_session(e, op, |backend| {
        let mut plans = FftPlanCache::with_capacity(NonZeroUsize::MIN);
        execute_fft_op(
            &fft_op,
            &a,
            backend,
            FftExecutionCache::caller_owned(&mut plans),
        )
    })
}

macro_rules! entries {
    ($($name:ident, $kind:ident, $options:ty, $operation:path, $wrap:ident, $out:ident;)*) => {$(
        pub(crate) fn $name<X: AsView + ?Sized>(
            a: &X,
            o: &$options,
            e: &mut dyn Engine,
        ) -> Res<$out<X>>
        where
            X::Repr: FftRepr,
        {
            <X::Repr as FftRepr>::$wrap($kind(a.as_read(), stringify!($name), $operation, o, e)?)
        }
    )*};
}

entries! {
    fft, one_axis, FftOptions, concrete_fft_operation, wrap_complex, Cx;
    ifft, one_axis, FftOptions, concrete_ifft_operation, wrap_complex, Cx;
    rfft, one_axis, FftOptions, concrete_rfft_operation, wrap_complex, Cx;
    irfft, one_axis, FftOptions, concrete_irfft_operation, wrap_real, Re;
    fftn, n_axes, FftnOptions, concrete_fft_operation, wrap_complex, Cx;
    ifftn, n_axes, FftnOptions, concrete_ifft_operation, wrap_complex, Cx;
    rfftn, n_axes, FftnOptions, concrete_rfft_operation, wrap_complex, Cx;
    irfftn, n_axes, FftnOptions, concrete_irfft_operation, wrap_real, Re;
}

// `_into` destinations follow the result representation, including real/complex changes.
macro_rules! into_entries {
    ($($name:ident, $kind:ident, $options:ty, $operation:path, $out:ident;)*) => {$(
        pub(crate) fn $name<X: AsView + ?Sized>(
            a: &X, o: &$options, e: &mut dyn Engine,
            dest: tenferro_tensor::Dest<<<$out<X> as AsView>::Repr as tenferro_tensor::Repr>::Write<'_>>,
        ) -> Res<()> where X::Repr: FftRepr {
            let target = crate::executor_into::overwrite(stringify!($name), dest)?;
            let target = <<$out<X> as AsView>::Repr as tenferro_tensor::Repr>::erase_write(target);
            let mut plans = FftPlanCache::default();
            crate::executor_into::$kind(a.as_read(), stringify!($name), $operation, o, &mut plans, e, tenferro_tensor::Dest::Overwrite(target))
        }
    )*};
}

into_entries! {
    fft_into, one_axis_into, FftOptions, concrete_fft_operation, Cx;
    ifft_into, one_axis_into, FftOptions, concrete_ifft_operation, Cx;
    rfft_into, one_axis_into, FftOptions, concrete_rfft_operation, Cx;
    irfft_into, one_axis_into, FftOptions, concrete_irfft_operation, Re;
    fftn_into, n_axes_into, FftnOptions, concrete_fft_operation, Cx;
    ifftn_into, n_axes_into, FftnOptions, concrete_ifft_operation, Cx;
    rfftn_into, n_axes_into, FftnOptions, concrete_rfft_operation, Cx;
    irfftn_into, n_axes_into, FftnOptions, concrete_irfft_operation, Re;
}

pub(crate) fn r2r<X: AsView + ?Sized>(a: &X, o: &R2rOptions, e: &mut dyn Engine) -> Res<Val<X>>
where
    X::Repr: FftRepr,
{
    let read = a.as_read();
    let out = match read.as_tensor() {
        Some(t) => {
            let spec = concrete_r2r_spec("r2r", o.kind, t.dtype(), t.shape(), o.n, o.axis, o.norm)?;
            with_fft_exec_session(e, "r2r", |backend| {
                execute_concrete_fft_op(t, &spec, backend)
            })?
        }
        None => {
            let spec = concrete_r2r_spec(
                "r2r",
                o.kind,
                read.dtype(),
                read.shape(),
                o.n,
                o.axis,
                o.norm,
            )?;
            with_fft_exec_session(e, "r2r", |backend| {
                let mut plans = FftPlanCache::with_capacity(NonZeroUsize::MIN);
                backend.execute_fft_read(
                    read.clone(),
                    &spec,
                    FftExecutionCache::caller_owned(&mut plans),
                )
            })?
        }
    };
    <X::Repr as tenferro_tensor::Repr>::wrap_value(out)
}

pub(crate) fn r2rn<X: AsView + ?Sized>(a: &X, o: &R2rnOptions, e: &mut dyn Engine) -> Res<Val<X>>
where
    X::Repr: FftRepr,
{
    let read = a.as_read();
    let rank = read.shape().len();
    let axes = o.resolved_axes(rank);
    let fft_op = validated_r2r_op(
        "r2rn",
        &o.kinds,
        Some(read.dtype()),
        rank,
        Some(read.shape()),
        o.shape.as_deref(),
        "shape",
        &axes,
        o.norm,
    )?;
    let out = with_fft_exec_session(e, "r2rn", |backend| {
        let mut plans = FftPlanCache::with_capacity(NonZeroUsize::MIN);
        execute_fft_op(
            &fft_op,
            &read,
            backend,
            FftExecutionCache::caller_owned(&mut plans),
        )
    })?;
    <X::Repr as tenferro_tensor::Repr>::wrap_value(out)
}

pub(crate) fn dht<X: AsView + ?Sized>(a: &X, o: &DhtOptions, e: &mut dyn Engine) -> Res<Val<X>>
where
    X::Repr: FftRepr,
{
    let read = a.as_read();
    let out = match read.as_tensor() {
        Some(t) => {
            let spec = concrete_dht_spec("dht", t.dtype(), t.shape(), o.n, o.axis, o.norm)?;
            with_fft_exec_session(e, "dht", |backend| {
                execute_concrete_fft_op(t, &spec, backend)
            })?
        }
        None => {
            let spec = concrete_dht_spec("dht", read.dtype(), read.shape(), o.n, o.axis, o.norm)?;
            with_fft_exec_session(e, "dht", |backend| {
                let mut plans = FftPlanCache::with_capacity(NonZeroUsize::MIN);
                backend.execute_fft_read(
                    read.clone(),
                    &spec,
                    FftExecutionCache::caller_owned(&mut plans),
                )
            })?
        }
    };
    <X::Repr as tenferro_tensor::Repr>::wrap_value(out)
}

pub(crate) fn dhtn<X: AsView + ?Sized>(a: &X, o: &DhtnOptions, e: &mut dyn Engine) -> Res<Val<X>>
where
    X::Repr: FftRepr,
{
    let read = a.as_read();
    let rank = read.shape().len();
    let axes = o.resolved_axes(rank);
    let fft_op = validated_dht_op(
        "dhtn",
        Some(read.dtype()),
        rank,
        Some(read.shape()),
        o.shape.as_deref(),
        "shape",
        &axes,
        o.norm,
    )?;
    let out = with_fft_exec_session(e, "dhtn", |backend| {
        let mut plans = FftPlanCache::with_capacity(NonZeroUsize::MIN);
        execute_fft_op(
            &fft_op,
            &read,
            backend,
            FftExecutionCache::caller_owned(&mut plans),
        )
    })?;
    <X::Repr as tenferro_tensor::Repr>::wrap_value(out)
}

pub(crate) fn r2r_into<X: AsView + ?Sized>(
    a: &X,
    o: &R2rOptions,
    e: &mut dyn Engine,
    dest: tenferro_tensor::Dest<<<Val<X> as AsView>::Repr as tenferro_tensor::Repr>::Write<'_>>,
) -> Res<()>
where
    X::Repr: FftRepr,
{
    let target = crate::executor_into::overwrite("r2r_into", dest)?;
    let target = <<Val<X> as AsView>::Repr as tenferro_tensor::Repr>::erase_write(target);
    let mut plans = FftPlanCache::default();
    crate::executor_into::r2r_into(
        a.as_read(),
        "r2r_into",
        o,
        &mut plans,
        e,
        tenferro_tensor::Dest::Overwrite(target),
    )
}

pub(crate) fn r2rn_into<X: AsView + ?Sized>(
    a: &X,
    o: &R2rnOptions,
    e: &mut dyn Engine,
    dest: tenferro_tensor::Dest<<<Val<X> as AsView>::Repr as tenferro_tensor::Repr>::Write<'_>>,
) -> Res<()>
where
    X::Repr: FftRepr,
{
    let target = crate::executor_into::overwrite("r2rn_into", dest)?;
    let target = <<Val<X> as AsView>::Repr as tenferro_tensor::Repr>::erase_write(target);
    let mut plans = FftPlanCache::default();
    crate::executor_into::r2rn_into(
        a.as_read(),
        "r2rn_into",
        o,
        &mut plans,
        e,
        tenferro_tensor::Dest::Overwrite(target),
    )
}

pub(crate) fn dht_into<X: AsView + ?Sized>(
    a: &X,
    o: &DhtOptions,
    e: &mut dyn Engine,
    dest: tenferro_tensor::Dest<<<Val<X> as AsView>::Repr as tenferro_tensor::Repr>::Write<'_>>,
) -> Res<()>
where
    X::Repr: FftRepr,
{
    let target = crate::executor_into::overwrite("dht_into", dest)?;
    let target = <<Val<X> as AsView>::Repr as tenferro_tensor::Repr>::erase_write(target);
    let mut plans = FftPlanCache::default();
    crate::executor_into::dht_into(
        a.as_read(),
        "dht_into",
        o,
        &mut plans,
        e,
        tenferro_tensor::Dest::Overwrite(target),
    )
}

pub(crate) fn dhtn_into<X: AsView + ?Sized>(
    a: &X,
    o: &DhtnOptions,
    e: &mut dyn Engine,
    dest: tenferro_tensor::Dest<<<Val<X> as AsView>::Repr as tenferro_tensor::Repr>::Write<'_>>,
) -> Res<()>
where
    X::Repr: FftRepr,
{
    let target = crate::executor_into::overwrite("dhtn_into", dest)?;
    let target = <<Val<X> as AsView>::Repr as tenferro_tensor::Repr>::erase_write(target);
    let mut plans = FftPlanCache::default();
    crate::executor_into::dhtn_into(
        a.as_read(),
        "dhtn_into",
        o,
        &mut plans,
        e,
        tenferro_tensor::Dest::Overwrite(target),
    )
}
