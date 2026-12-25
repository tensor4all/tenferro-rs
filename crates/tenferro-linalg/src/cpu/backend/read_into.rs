//! Direct `*_read_into` routes of the CPU backend (#2770).
//!
//! Each route checks that its operands and destinations are host tensors of one placement, then
//! hands the provider the destinations' own storage (`faer_linalg::direct`). The workspace is the
//! engine's pooled scratch, so a warm session allocates nothing per call. A call the direct route
//! cannot take (a managed or device operand, a strided destination, an empty operand, an
//! unsupported dtype) runs the portable default of `crate::backend`, which computes the result
//! and copies it in; the answer is the same either way.

use tenferro_cpu::CpuEngine;
use tenferro_tensor::{DType, TensorRead, TensorView, TensorViewMut, TensorWrite};

use crate::cpu::linalg::faer_linalg as faer;
use crate::options::{EighOptions, QrGauge, QrOptions, SvdOptions};
use crate::provider as defaults;
use crate::{
    Eig, Eigh, FullPivLu, FullPivLuTruncated, FullPivLuTruncation, Lu, Qr, RankRevealingQrOptions,
    RankRevealingQrResult, Svd,
};

fn linalg_dtype(dtype: DType) -> bool {
    matches!(dtype, DType::F32 | DType::F64 | DType::C32 | DType::C64)
}

/// Whether the call can take the direct route: every operand and destination is a host tensor of
/// the first operand's placement, and the dtype is one the provider computes.
fn direct_candidate(inputs: &[&TensorRead<'_>], outs: &[&TensorWrite<'_>]) -> bool {
    let Some(first) = inputs.first() else {
        return false;
    };
    linalg_dtype(first.dtype())
        && inputs
            .iter()
            .all(|input| input.backend_family().is_none() && input.placement() == first.placement())
        && outs.iter().all(|out| {
            let out = out.as_read();
            out.backend_family().is_none() && out.placement() == first.placement()
        })
}

pub(super) fn cholesky(
    engine: &mut CpuEngine,
    input: TensorRead<'_>,
    out: TensorWrite<'_>,
) -> tenferro_tensor::Result<()> {
    const OP: &str = "cholesky_read_into";
    tenferro_tensor::backend::validate_read_into_destination(
        OP,
        std::slice::from_ref(&input),
        &out,
    )?;
    if !direct_candidate(&[&input], &[&out]) {
        return defaults::cholesky_read_into_default(engine, input, out);
    }
    let a = input.clone().try_host(OP)?.into_dynamic();
    let mut x = out.try_mut_host(OP)?.into_dynamic();
    let done = engine.with_linalg_pool(|exec, buffers| match (&a, &mut x) {
        #[cfg(feature = "dtype-f32")]
        (TensorView::F32(a), TensorViewMut::F32(x)) => faer::cholesky_into(exec, buffers, a, x),
        #[cfg(feature = "dtype-f64")]
        (TensorView::F64(a), TensorViewMut::F64(x)) => faer::cholesky_into(exec, buffers, a, x),
        #[cfg(feature = "dtype-c32")]
        (TensorView::C32(a), TensorViewMut::C32(x)) => faer::cholesky_into(exec, buffers, a, x),
        #[cfg(feature = "dtype-c64")]
        (TensorView::C64(a), TensorViewMut::C64(x)) => faer::cholesky_into(exec, buffers, a, x),
        _ => Ok(false),
    })?;
    if done {
        return Ok(());
    }
    defaults::cholesky_read_into_default(engine, input, TensorWrite::from_view(x))
}

pub(super) fn eigh(
    engine: &mut CpuEngine,
    input: TensorRead<'_>,
    options: EighOptions,
    out: Eigh<TensorWrite<'_>, TensorWrite<'_>>,
) -> tenferro_tensor::Result<()> {
    const OP: &str = "eigh_read_into";
    for dest in [&out.values, &out.vectors] {
        tenferro_tensor::backend::validate_read_into_destination(
            OP,
            std::slice::from_ref(&input),
            dest,
        )?;
    }
    // Gauge, triangle and driver options reshape or post-process the result: the default
    // composes them from the public entry.
    if options != EighOptions::default()
        || !direct_candidate(&[&input], &[&out.values, &out.vectors])
    {
        return defaults::eigh_read_into_default(engine, input, options, out);
    }
    let a = input.clone().try_host(OP)?.into_dynamic();
    let mut values = out.values.try_mut_host(OP)?.into_dynamic();
    let mut vectors = out.vectors.try_mut_host(OP)?.into_dynamic();
    let done = engine.with_linalg_pool(|exec, buffers| match (&a, &mut values, &mut vectors) {
        #[cfg(feature = "dtype-f32")]
        (TensorView::F32(a), TensorViewMut::F32(v), TensorViewMut::F32(w)) => {
            faer::eigh_into(exec, buffers, a, v, w)
        }
        #[cfg(feature = "dtype-f64")]
        (TensorView::F64(a), TensorViewMut::F64(v), TensorViewMut::F64(w)) => {
            faer::eigh_into(exec, buffers, a, v, w)
        }
        #[cfg(feature = "dtype-c32")]
        (TensorView::C32(a), TensorViewMut::F32(v), TensorViewMut::C32(w)) => {
            faer::eigh_into(exec, buffers, a, v, w)
        }
        #[cfg(feature = "dtype-c64")]
        (TensorView::C64(a), TensorViewMut::F64(v), TensorViewMut::C64(w)) => {
            faer::eigh_into(exec, buffers, a, v, w)
        }
        _ => Ok(false),
    })?;
    if done {
        return Ok(());
    }
    defaults::eigh_read_into_default(
        engine,
        input,
        options,
        Eigh {
            values: TensorWrite::from_view(values),
            vectors: TensorWrite::from_view(vectors),
        },
    )
}

pub(super) fn eigh_values(
    engine: &mut CpuEngine,
    input: TensorRead<'_>,
    driver: crate::EighDriver,
    out: TensorWrite<'_>,
) -> tenferro_tensor::Result<()> {
    const OP: &str = "eigh_values_read_into";
    tenferro_tensor::backend::validate_read_into_destination(
        OP,
        std::slice::from_ref(&input),
        &out,
    )?;
    if !direct_candidate(&[&input], &[&out]) {
        return defaults::eigh_values_read_into_default(engine, input, driver, out);
    }
    let a = input.clone().try_host(OP)?.into_dynamic();
    let mut values = out.try_mut_host(OP)?.into_dynamic();
    let done = engine.with_linalg_pool(|exec, buffers| match (&a, &mut values) {
        #[cfg(feature = "dtype-f32")]
        (TensorView::F32(a), TensorViewMut::F32(v)) => faer::eigh_values_into(exec, buffers, a, v),
        #[cfg(feature = "dtype-f64")]
        (TensorView::F64(a), TensorViewMut::F64(v)) => faer::eigh_values_into(exec, buffers, a, v),
        #[cfg(feature = "dtype-c32")]
        (TensorView::C32(a), TensorViewMut::F32(v)) => faer::eigh_values_into(exec, buffers, a, v),
        #[cfg(feature = "dtype-c64")]
        (TensorView::C64(a), TensorViewMut::F64(v)) => faer::eigh_values_into(exec, buffers, a, v),
        _ => Ok(false),
    })?;
    if done {
        return Ok(());
    }
    defaults::eigh_values_read_into_default(engine, input, driver, TensorWrite::from_view(values))
}

/// Try the direct CPU write path for `eig_into`.
///
/// Returns `Ok(None)` when both destinations were written directly and eigenvector columns were
/// normalized in place, or `Ok(Some(out))` without touching either destination when the call
/// should take the compute-and-copy route (for example non-compact destinations, negative-stride
/// or empty inputs, non-host storage, or a compiled-out dtype).
pub(crate) fn try_eig_direct<'a>(
    engine: &mut CpuEngine,
    input: TensorRead<'_>,
    out: Eig<TensorWrite<'a>>,
) -> tenferro_tensor::Result<Option<Eig<TensorWrite<'a>>>> {
    const OP: &str = "eig_into";
    if !direct_candidate(&[&input], &[&out.values, &out.vectors]) {
        return Ok(Some(out));
    }
    let a = input.try_host(OP)?.into_dynamic();
    let mut values = out.values.try_mut_host(OP)?.into_dynamic();
    let mut vectors = out.vectors.try_mut_host(OP)?.into_dynamic();
    let done = engine.with_linalg_pool(|exec, buffers| match (&a, &mut values, &mut vectors) {
        #[cfg(feature = "dtype-f32")]
        (TensorView::F32(a), TensorViewMut::C32(v), TensorViewMut::C32(w)) => {
            faer::eig_into(exec, buffers, a, v, w)
        }
        #[cfg(feature = "dtype-f64")]
        (TensorView::F64(a), TensorViewMut::C64(v), TensorViewMut::C64(w)) => {
            faer::eig_into(exec, buffers, a, v, w)
        }
        #[cfg(feature = "dtype-c32")]
        (TensorView::C32(a), TensorViewMut::C32(v), TensorViewMut::C32(w)) => {
            faer::eig_into(exec, buffers, a, v, w)
        }
        #[cfg(feature = "dtype-c64")]
        (TensorView::C64(a), TensorViewMut::C64(v), TensorViewMut::C64(w)) => {
            faer::eig_into(exec, buffers, a, v, w)
        }
        _ => Ok(false),
    })?;
    if done {
        return Ok(None);
    }
    Ok(Some(Eig {
        values: TensorWrite::from_view(values),
        vectors: TensorWrite::from_view(vectors),
    }))
}

/// Try the direct CPU write path for `eigvals_into`.
///
/// Returns `Ok(None)` when `out` was written directly, or `Ok(Some(out))` without touching `out`
/// when the call should take the compute-and-copy route.
pub(crate) fn try_eig_values_direct<'a>(
    engine: &mut CpuEngine,
    input: TensorRead<'_>,
    out: TensorWrite<'a>,
) -> tenferro_tensor::Result<Option<TensorWrite<'a>>> {
    const OP: &str = "eigvals_into";
    if !direct_candidate(&[&input], &[&out]) {
        return Ok(Some(out));
    }
    let a = input.try_host(OP)?.into_dynamic();
    let mut values = out.try_mut_host(OP)?.into_dynamic();
    let done = engine.with_linalg_pool(|exec, buffers| match (&a, &mut values) {
        #[cfg(feature = "dtype-f32")]
        (TensorView::F32(a), TensorViewMut::C32(v)) => faer::eig_values_into(exec, buffers, a, v),
        #[cfg(feature = "dtype-f64")]
        (TensorView::F64(a), TensorViewMut::C64(v)) => faer::eig_values_into(exec, buffers, a, v),
        #[cfg(feature = "dtype-c32")]
        (TensorView::C32(a), TensorViewMut::C32(v)) => faer::eig_values_into(exec, buffers, a, v),
        #[cfg(feature = "dtype-c64")]
        (TensorView::C64(a), TensorViewMut::C64(v)) => faer::eig_values_into(exec, buffers, a, v),
        _ => Ok(false),
    })?;
    if done {
        return Ok(None);
    }
    Ok(Some(TensorWrite::from_view(values)))
}

pub(super) fn svd(
    engine: &mut CpuEngine,
    input: TensorRead<'_>,
    options: SvdOptions,
    out: Svd<TensorWrite<'_>, TensorWrite<'_>>,
) -> tenferro_tensor::Result<()> {
    const OP: &str = "svd_read_into";
    for dest in [&out.u, &out.s, &out.vh] {
        tenferro_tensor::backend::validate_read_into_destination(
            OP,
            std::slice::from_ref(&input),
            dest,
        )?;
    }
    // Only the default thin decomposition has a direct provider write: the full-matrices shape,
    // gauge and driver options go through the public entry.
    if options != SvdOptions::default() || !direct_candidate(&[&input], &[&out.u, &out.s, &out.vh])
    {
        return defaults::svd_read_into_default(engine, input, options, out);
    }
    let a = input.clone().try_host(OP)?.into_dynamic();
    let mut u = out.u.try_mut_host(OP)?.into_dynamic();
    let mut s = out.s.try_mut_host(OP)?.into_dynamic();
    let mut vh = out.vh.try_mut_host(OP)?.into_dynamic();
    let done = engine.with_linalg_pool(|exec, buffers| match (&a, &mut u, &mut s, &mut vh) {
        #[cfg(feature = "dtype-f32")]
        (
            TensorView::F32(a),
            TensorViewMut::F32(u),
            TensorViewMut::F32(s),
            TensorViewMut::F32(vh),
        ) => faer::svd_into(exec, buffers, a, u, s, vh),
        #[cfg(feature = "dtype-f64")]
        (
            TensorView::F64(a),
            TensorViewMut::F64(u),
            TensorViewMut::F64(s),
            TensorViewMut::F64(vh),
        ) => faer::svd_into(exec, buffers, a, u, s, vh),
        #[cfg(feature = "dtype-c32")]
        (
            TensorView::C32(a),
            TensorViewMut::C32(u),
            TensorViewMut::F32(s),
            TensorViewMut::C32(vh),
        ) => faer::svd_into(exec, buffers, a, u, s, vh),
        #[cfg(feature = "dtype-c64")]
        (
            TensorView::C64(a),
            TensorViewMut::C64(u),
            TensorViewMut::F64(s),
            TensorViewMut::C64(vh),
        ) => faer::svd_into(exec, buffers, a, u, s, vh),
        _ => Ok(false),
    })?;
    if done {
        return Ok(());
    }
    defaults::svd_read_into_default(
        engine,
        input,
        options,
        Svd {
            u: TensorWrite::from_view(u),
            s: TensorWrite::from_view(s),
            vh: TensorWrite::from_view(vh),
        },
    )
}

pub(super) fn svd_values(
    engine: &mut CpuEngine,
    input: TensorRead<'_>,
    driver: crate::SvdDriver,
    out: TensorWrite<'_>,
) -> tenferro_tensor::Result<()> {
    const OP: &str = "svd_values_read_into";
    tenferro_tensor::backend::validate_read_into_destination(
        OP,
        std::slice::from_ref(&input),
        &out,
    )?;
    if !direct_candidate(&[&input], &[&out]) {
        return defaults::svd_values_read_into_default(engine, input, driver, out);
    }
    let a = input.clone().try_host(OP)?.into_dynamic();
    let mut values = out.try_mut_host(OP)?.into_dynamic();
    let done = engine.with_linalg_pool(|exec, buffers| match (&a, &mut values) {
        #[cfg(feature = "dtype-f32")]
        (TensorView::F32(a), TensorViewMut::F32(s)) => faer::svd_values_into(exec, buffers, a, s),
        #[cfg(feature = "dtype-f64")]
        (TensorView::F64(a), TensorViewMut::F64(s)) => faer::svd_values_into(exec, buffers, a, s),
        #[cfg(feature = "dtype-c32")]
        (TensorView::C32(a), TensorViewMut::F32(s)) => faer::svd_values_into(exec, buffers, a, s),
        #[cfg(feature = "dtype-c64")]
        (TensorView::C64(a), TensorViewMut::F64(s)) => faer::svd_values_into(exec, buffers, a, s),
        _ => Ok(false),
    })?;
    if done {
        return Ok(());
    }
    defaults::svd_values_read_into_default(engine, input, driver, TensorWrite::from_view(values))
}

pub(super) fn qr(
    engine: &mut CpuEngine,
    input: TensorRead<'_>,
    options: QrOptions,
    out: Qr<TensorWrite<'_>>,
) -> tenferro_tensor::Result<()> {
    const OP: &str = "qr_read_into";
    for dest in [&out.q, &out.r] {
        tenferro_tensor::backend::validate_read_into_destination(
            OP,
            std::slice::from_ref(&input),
            dest,
        )?;
    }
    // A gauge rewrites the factors after the provider ran: the default composes it.
    if options != QrOptions::default() || !direct_candidate(&[&input], &[&out.q, &out.r]) {
        return defaults::qr_read_into_default(engine, input, options, out);
    }
    let a = input.clone().try_host(OP)?.into_dynamic();
    let mut q = out.q.try_mut_host(OP)?.into_dynamic();
    let mut r = out.r.try_mut_host(OP)?.into_dynamic();
    let done = engine.with_linalg_pool(|exec, buffers| match (&a, &mut q, &mut r) {
        #[cfg(feature = "dtype-f32")]
        (TensorView::F32(a), TensorViewMut::F32(q), TensorViewMut::F32(r)) => {
            faer::qr_into(exec, buffers, a, q, r)
        }
        #[cfg(feature = "dtype-f64")]
        (TensorView::F64(a), TensorViewMut::F64(q), TensorViewMut::F64(r)) => {
            faer::qr_into(exec, buffers, a, q, r)
        }
        #[cfg(feature = "dtype-c32")]
        (TensorView::C32(a), TensorViewMut::C32(q), TensorViewMut::C32(r)) => {
            faer::qr_into(exec, buffers, a, q, r)
        }
        #[cfg(feature = "dtype-c64")]
        (TensorView::C64(a), TensorViewMut::C64(q), TensorViewMut::C64(r)) => {
            faer::qr_into(exec, buffers, a, q, r)
        }
        _ => Ok(false),
    })?;
    if done {
        return Ok(());
    }
    defaults::qr_read_into_default(
        engine,
        input,
        options,
        Qr {
            q: TensorWrite::from_view(q),
            r: TensorWrite::from_view(r),
        },
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn triangular_solve(
    engine: &mut CpuEngine,
    a: TensorRead<'_>,
    b: TensorRead<'_>,
    flags: faer::TriangularFlags,
    out: TensorWrite<'_>,
) -> tenferro_tensor::Result<()> {
    const OP: &str = "triangular_solve_read_into";
    tenferro_tensor::backend::validate_read_into_destination(OP, &[a.clone(), b.clone()], &out)?;
    let fallback = |engine: &mut CpuEngine, a, b, out| {
        defaults::triangular_solve_read_into_default(
            engine,
            a,
            b,
            flags.left_side,
            flags.lower,
            flags.transpose_a,
            flags.unit_diagonal,
            out,
        )
    };
    if !direct_candidate(&[&a, &b], &[&out]) || a.dtype() != b.dtype() {
        return fallback(engine, a, b, out);
    }
    let av = a.clone().try_host(OP)?.into_dynamic();
    let bv = b.clone().try_host(OP)?.into_dynamic();
    let mut x = out.try_mut_host(OP)?.into_dynamic();
    let done = engine.with_linalg_pool(|exec, buffers| match (&av, &bv, &mut x) {
        #[cfg(feature = "dtype-f32")]
        (TensorView::F32(a), TensorView::F32(b), TensorViewMut::F32(x)) => {
            faer::triangular_solve_into(exec, buffers, a, b, flags, x)
        }
        #[cfg(feature = "dtype-f64")]
        (TensorView::F64(a), TensorView::F64(b), TensorViewMut::F64(x)) => {
            faer::triangular_solve_into(exec, buffers, a, b, flags, x)
        }
        #[cfg(feature = "dtype-c32")]
        (TensorView::C32(a), TensorView::C32(b), TensorViewMut::C32(x)) => {
            faer::triangular_solve_into(exec, buffers, a, b, flags, x)
        }
        #[cfg(feature = "dtype-c64")]
        (TensorView::C64(a), TensorView::C64(b), TensorViewMut::C64(x)) => {
            faer::triangular_solve_into(exec, buffers, a, b, flags, x)
        }
        _ => Ok(false),
    })?;
    if done {
        return Ok(());
    }
    fallback(engine, a, b, TensorWrite::from_view(x))
}

pub(super) fn lu(
    engine: &mut CpuEngine,
    input: TensorRead<'_>,
    out: Lu<TensorWrite<'_>, TensorWrite<'_>>,
) -> tenferro_tensor::Result<()> {
    const OP: &str = "lu_read_into";
    defaults::preflight_lu_read_into(&input, &out)?;
    if !direct_candidate(&[&input], &[&out.p, &out.l, &out.u, &out.parity]) {
        return defaults::lu_read_into_default(engine, input, out);
    }
    let a = input.clone().try_host(OP)?.into_dynamic();
    let mut p = out.p.try_mut_host(OP)?.into_dynamic();
    let mut l = out.l.try_mut_host(OP)?.into_dynamic();
    let mut u = out.u.try_mut_host(OP)?.into_dynamic();
    let mut parity = out.parity.try_mut_host(OP)?.into_dynamic();
    let done = engine.with_linalg_pool(|exec, buffers| {
        match (&a, &mut p, &mut l, &mut u, &mut parity) {
            #[cfg(feature = "dtype-f32")]
            (
                TensorView::F32(a),
                TensorViewMut::F32(p),
                TensorViewMut::F32(l),
                TensorViewMut::F32(u),
                TensorViewMut::F32(parity),
            ) => faer::lu_into(exec, buffers, a, p, l, u, parity),
            #[cfg(feature = "dtype-f64")]
            (
                TensorView::F64(a),
                TensorViewMut::F64(p),
                TensorViewMut::F64(l),
                TensorViewMut::F64(u),
                TensorViewMut::F64(parity),
            ) => faer::lu_into(exec, buffers, a, p, l, u, parity),
            #[cfg(feature = "dtype-c32")]
            (
                TensorView::C32(a),
                TensorViewMut::C32(p),
                TensorViewMut::C32(l),
                TensorViewMut::C32(u),
                TensorViewMut::C32(parity),
            ) => faer::lu_into(exec, buffers, a, p, l, u, parity),
            #[cfg(feature = "dtype-c64")]
            (
                TensorView::C64(a),
                TensorViewMut::C64(p),
                TensorViewMut::C64(l),
                TensorViewMut::C64(u),
                TensorViewMut::C64(parity),
            ) => faer::lu_into(exec, buffers, a, p, l, u, parity),
            _ => Ok(false),
        }
    })?;
    if done {
        return Ok(());
    }
    defaults::lu_read_into_default(
        engine,
        input,
        Lu {
            p: TensorWrite::from_view(p),
            l: TensorWrite::from_view(l),
            u: TensorWrite::from_view(u),
            parity: TensorWrite::from_view(parity),
        },
    )
}

pub(super) fn full_piv_lu(
    engine: &mut CpuEngine,
    input: TensorRead<'_>,
    out: FullPivLu<TensorWrite<'_>, TensorWrite<'_>>,
) -> tenferro_tensor::Result<()> {
    const OP: &str = "full_piv_lu_read_into";
    defaults::preflight_full_piv_lu_read_into(&input, &out)?;
    if !direct_candidate(&[&input], &[&out.p, &out.l, &out.u, &out.q, &out.parity]) {
        return defaults::full_piv_lu_read_into_default(engine, input, out);
    }
    let a = input.clone().try_host(OP)?.into_dynamic();
    let mut p = out.p.try_mut_host(OP)?.into_dynamic();
    let mut l = out.l.try_mut_host(OP)?.into_dynamic();
    let mut u = out.u.try_mut_host(OP)?.into_dynamic();
    let mut q = out.q.try_mut_host(OP)?.into_dynamic();
    let mut parity = out.parity.try_mut_host(OP)?.into_dynamic();
    let done = engine.with_linalg_pool(|exec, buffers| {
        match (&a, &mut p, &mut l, &mut u, &mut q, &mut parity) {
            #[cfg(feature = "dtype-f32")]
            (
                TensorView::F32(a),
                TensorViewMut::F32(p),
                TensorViewMut::F32(l),
                TensorViewMut::F32(u),
                TensorViewMut::F32(q),
                TensorViewMut::F32(parity),
            ) => faer::full_piv_lu_into(exec, buffers, a, p, l, u, q, parity),
            #[cfg(feature = "dtype-f64")]
            (
                TensorView::F64(a),
                TensorViewMut::F64(p),
                TensorViewMut::F64(l),
                TensorViewMut::F64(u),
                TensorViewMut::F64(q),
                TensorViewMut::F64(parity),
            ) => faer::full_piv_lu_into(exec, buffers, a, p, l, u, q, parity),
            #[cfg(feature = "dtype-c32")]
            (
                TensorView::C32(a),
                TensorViewMut::C32(p),
                TensorViewMut::C32(l),
                TensorViewMut::C32(u),
                TensorViewMut::C32(q),
                TensorViewMut::F32(parity),
            ) => faer::full_piv_lu_into(exec, buffers, a, p, l, u, q, parity),
            #[cfg(feature = "dtype-c64")]
            (
                TensorView::C64(a),
                TensorViewMut::C64(p),
                TensorViewMut::C64(l),
                TensorViewMut::C64(u),
                TensorViewMut::C64(q),
                TensorViewMut::F64(parity),
            ) => faer::full_piv_lu_into(exec, buffers, a, p, l, u, q, parity),
            _ => Ok(false),
        }
    })?;
    if done {
        return Ok(());
    }
    defaults::full_piv_lu_read_into_default(
        engine,
        input,
        FullPivLu {
            p: TensorWrite::from_view(p),
            l: TensorWrite::from_view(l),
            u: TensorWrite::from_view(u),
            q: TensorWrite::from_view(q),
            parity: TensorWrite::from_view(parity),
        },
    )
}

pub(super) fn full_piv_lu_truncated(
    engine: &mut CpuEngine,
    input: TensorRead<'_>,
    truncation: FullPivLuTruncation,
    out: FullPivLuTruncated<TensorWrite<'_>, TensorWrite<'_>, TensorWrite<'_>>,
) -> tenferro_tensor::Result<()> {
    const OP: &str = "full_piv_lu_truncated_read_into";
    defaults::preflight_full_piv_lu_truncated_read_into(&input, truncation, &out)?;
    if !direct_candidate(
        &[&input],
        &[&out.p, &out.l, &out.u, &out.q, &out.parity, &out.rank],
    ) {
        return defaults::full_piv_lu_truncated_read_into_default(engine, input, truncation, out);
    }
    let a = input.clone().try_host(OP)?.into_dynamic();
    let mut p = out.p.try_mut_host(OP)?.into_dynamic();
    let mut l = out.l.try_mut_host(OP)?.into_dynamic();
    let mut u = out.u.try_mut_host(OP)?.into_dynamic();
    let mut q = out.q.try_mut_host(OP)?.into_dynamic();
    let mut parity = out.parity.try_mut_host(OP)?.into_dynamic();
    let mut rank = out.rank.try_mut_host(OP)?.into_dynamic();
    let done = engine.with_linalg_pool(|exec, buffers| {
        match (&a, &mut p, &mut l, &mut u, &mut q, &mut parity, &mut rank) {
            #[cfg(feature = "dtype-f32")]
            (
                TensorView::F32(a),
                TensorViewMut::F32(p),
                TensorViewMut::F32(l),
                TensorViewMut::F32(u),
                TensorViewMut::F32(q),
                TensorViewMut::F32(parity),
                TensorViewMut::I64(rank),
            ) => faer::full_piv_lu_truncated_into(
                exec, buffers, a, truncation, p, l, u, q, parity, rank,
            ),
            #[cfg(feature = "dtype-f64")]
            (
                TensorView::F64(a),
                TensorViewMut::F64(p),
                TensorViewMut::F64(l),
                TensorViewMut::F64(u),
                TensorViewMut::F64(q),
                TensorViewMut::F64(parity),
                TensorViewMut::I64(rank),
            ) => faer::full_piv_lu_truncated_into(
                exec, buffers, a, truncation, p, l, u, q, parity, rank,
            ),
            #[cfg(feature = "dtype-c32")]
            (
                TensorView::C32(a),
                TensorViewMut::C32(p),
                TensorViewMut::C32(l),
                TensorViewMut::C32(u),
                TensorViewMut::C32(q),
                TensorViewMut::F32(parity),
                TensorViewMut::I64(rank),
            ) => faer::full_piv_lu_truncated_into(
                exec, buffers, a, truncation, p, l, u, q, parity, rank,
            ),
            #[cfg(feature = "dtype-c64")]
            (
                TensorView::C64(a),
                TensorViewMut::C64(p),
                TensorViewMut::C64(l),
                TensorViewMut::C64(u),
                TensorViewMut::C64(q),
                TensorViewMut::F64(parity),
                TensorViewMut::I64(rank),
            ) => faer::full_piv_lu_truncated_into(
                exec, buffers, a, truncation, p, l, u, q, parity, rank,
            ),
            _ => Ok(false),
        }
    })?;
    if done {
        return Ok(());
    }
    defaults::full_piv_lu_truncated_read_into_default(
        engine,
        input,
        truncation,
        FullPivLuTruncated {
            p: TensorWrite::from_view(p),
            l: TensorWrite::from_view(l),
            u: TensorWrite::from_view(u),
            q: TensorWrite::from_view(q),
            parity: TensorWrite::from_view(parity),
            rank: TensorWrite::from_view(rank),
        },
    )
}

pub(super) fn rank_revealing_qr(
    engine: &mut CpuEngine,
    input: TensorRead<'_>,
    options: RankRevealingQrOptions,
    out: RankRevealingQrResult<TensorWrite<'_>, TensorWrite<'_>>,
) -> tenferro_tensor::Result<()> {
    const OP: &str = "rank_revealing_qr_read_into";
    defaults::preflight_rank_revealing_qr_read_into(&input, options, &out)?;
    // A non-raw gauge rewrites Q and R after the provider ran: the default composes it.
    if options.gauge != QrGauge::Raw
        || !direct_candidate(
            &[&input],
            &[&out.q, &out.r, &out.column_permutation, &out.rank],
        )
    {
        return defaults::rank_revealing_qr_read_into_default(engine, input, options, out);
    }
    let a = input.clone().try_host(OP)?.into_dynamic();
    let mut q = out.q.try_mut_host(OP)?.into_dynamic();
    let mut r = out.r.try_mut_host(OP)?.into_dynamic();
    let mut perm = out.column_permutation.try_mut_host(OP)?.into_dynamic();
    let mut rank = out.rank.try_mut_host(OP)?.into_dynamic();
    let done = engine.with_linalg_pool(|exec, buffers| {
        match (&a, &mut q, &mut r, &mut perm, &mut rank) {
            #[cfg(feature = "dtype-f32")]
            (
                TensorView::F32(a),
                TensorViewMut::F32(q),
                TensorViewMut::F32(r),
                TensorViewMut::I64(perm),
                TensorViewMut::I64(rank),
            ) => faer::rank_revealing_qr_into(exec, buffers, a, options, q, r, perm, rank),
            #[cfg(feature = "dtype-f64")]
            (
                TensorView::F64(a),
                TensorViewMut::F64(q),
                TensorViewMut::F64(r),
                TensorViewMut::I64(perm),
                TensorViewMut::I64(rank),
            ) => faer::rank_revealing_qr_into(exec, buffers, a, options, q, r, perm, rank),
            #[cfg(feature = "dtype-c32")]
            (
                TensorView::C32(a),
                TensorViewMut::C32(q),
                TensorViewMut::C32(r),
                TensorViewMut::I64(perm),
                TensorViewMut::I64(rank),
            ) => faer::rank_revealing_qr_into(exec, buffers, a, options, q, r, perm, rank),
            #[cfg(feature = "dtype-c64")]
            (
                TensorView::C64(a),
                TensorViewMut::C64(q),
                TensorViewMut::C64(r),
                TensorViewMut::I64(perm),
                TensorViewMut::I64(rank),
            ) => faer::rank_revealing_qr_into(exec, buffers, a, options, q, r, perm, rank),
            _ => Ok(false),
        }
    })?;
    if done {
        return Ok(());
    }
    defaults::rank_revealing_qr_read_into_default(
        engine,
        input,
        options,
        RankRevealingQrResult {
            q: TensorWrite::from_view(q),
            r: TensorWrite::from_view(r),
            column_permutation: TensorWrite::from_view(perm),
            rank: TensorWrite::from_view(rank),
        },
    )
}
pub(super) fn full_piv_lu_solve(
    engine: &mut CpuEngine,
    a: TensorRead<'_>,
    b: TensorRead<'_>,
    out: TensorWrite<'_>,
) -> tenferro_tensor::Result<()> {
    const OP: &str = "full_piv_lu_solve_read_into";
    defaults::validate_solve_read_into(OP, &a, &b, &out)?;
    if !direct_candidate(&[&a, &b], &[&out]) || a.dtype() != b.dtype() {
        // The fallback runs on the CPU engine: refuse a destination the CPU cannot write
        // before the solve factorizes `a`.
        out.as_read().try_host(OP)?;
        return defaults::full_piv_lu_solve_read_into_default(engine, a, b, out);
    }
    let vector_rhs = super::is_vector_rhs(a.shape(), b.shape());
    let av = a.clone().try_host(OP)?.into_dynamic();
    let bv = b.clone().try_host(OP)?.into_dynamic();
    let mut x = out.try_mut_host(OP)?.into_dynamic();
    let done = engine.with_linalg_pool(|exec, buffers| match (&av, &bv, &mut x) {
        #[cfg(feature = "dtype-f32")]
        (TensorView::F32(a), TensorView::F32(b), TensorViewMut::F32(x)) => {
            faer::full_piv_lu_solve_into(exec, buffers, a, b, vector_rhs, x)
        }
        #[cfg(feature = "dtype-f64")]
        (TensorView::F64(a), TensorView::F64(b), TensorViewMut::F64(x)) => {
            faer::full_piv_lu_solve_into(exec, buffers, a, b, vector_rhs, x)
        }
        #[cfg(feature = "dtype-c32")]
        (TensorView::C32(a), TensorView::C32(b), TensorViewMut::C32(x)) => {
            faer::full_piv_lu_solve_into(exec, buffers, a, b, vector_rhs, x)
        }
        #[cfg(feature = "dtype-c64")]
        (TensorView::C64(a), TensorView::C64(b), TensorViewMut::C64(x)) => {
            faer::full_piv_lu_solve_into(exec, buffers, a, b, vector_rhs, x)
        }
        _ => Ok(false),
    })?;
    if done {
        return Ok(());
    }
    defaults::full_piv_lu_solve_read_into_default(engine, a, b, TensorWrite::from_view(x))
}
