//! Concrete forward bodies of the registry (`LinalgOps`).
//!
//! Every public entry is generic over the input adapter and delegates to one
//! dtype-erased body over [`TensorRead`]; the body re-uses the existing entries
//! so every input kind returns bit-identical results to the former API:
//!
//! - a lane engine (`CpuEngine::with_lanes`) is tried first by the entry
//!   itself (see `crate::lane`);
//! - an operand that is exactly an owned [`Tensor`] takes the owned route of
//!   [`OwnedLinalg`](crate::OwnedLinalg);
//! - any other operand (a view, a typed tensor) takes the borrowed route of
//!   [`ReadLinalg`](crate::ReadLinalg).
//!
//! The result is re-wrapped through [`LinalgRepr`](crate::LinalgRepr)'s checked
//! downcasts for typed inputs.

use tenferro_cpu::with_cpu_engine;
use tenferro_tensor::{
    AsView, DType, Dest, DestMode, Engine, Error, Repr, Tensor, TensorRead, TensorWrite,
};

use super::repr::LinalgRepr;
use crate::dtype::{complex_values_dtype, real_values_dtype};
use crate::flags::{Diag, KeepDims, MatOp, Side, Uplo};
use crate::options::{
    CholeskyOptions, EighOptions, EigvalshOptions, NormOptions, PinvOptions, QrOptions, SvdDriver,
    SvdOptions, SvdvalsOptions, TriangularSolveOptions,
};
use crate::provider::with_linalg_backend;
use crate::results::{Eig, Eigh, FullPivLu, Lu, Qr, Slogdet, Svd};
use crate::tensor_ext::{
    ensure_float_or_complex, validate_composite_destination_metadata,
    validate_destination_residency, ClosingStep,
};
use crate::{
    lane, EighDriver, FullPivLuTruncated, FullPivLuTruncation, HouseholderQr, OwnedLinalg,
    RankRevealingQrOptions, RankRevealingQrResult, ReadLinalg, SvdShape,
};

type Res<T> = tenferro_tensor::Result<T>;
type Val<X> = <<X as AsView>::Repr as Repr>::Value;
type Re<X> = <<X as AsView>::Repr as LinalgRepr>::Real;
type Cx<X> = <<X as AsView>::Repr as LinalgRepr>::Complex;
type Ix<X> = <<X as AsView>::Repr as LinalgRepr>::Index;

fn val<X: AsView + ?Sized>(t: Tensor) -> Res<Val<X>>
where
    X::Repr: LinalgRepr,
{
    <X::Repr as Repr>::wrap_value(t)
}

fn re<X: AsView + ?Sized>(t: Tensor) -> Res<Re<X>>
where
    X::Repr: LinalgRepr,
{
    <X::Repr as LinalgRepr>::wrap_real(t)
}

fn cx<X: AsView + ?Sized>(t: Tensor) -> Res<Cx<X>>
where
    X::Repr: LinalgRepr,
{
    <X::Repr as LinalgRepr>::wrap_complex(t)
}

fn ix<X: AsView + ?Sized>(t: Tensor) -> Res<Ix<X>>
where
    X::Repr: LinalgRepr,
{
    <X::Repr as LinalgRepr>::wrap_index(t)
}

/// Runs `owned` for an operand that is exactly an owned tensor, `read` otherwise.
fn route<R>(
    a: TensorRead<'_>,
    e: &mut dyn Engine,
    owned: impl FnOnce(&Tensor, &mut dyn Engine) -> R,
    read: impl FnOnce(TensorRead<'_>, &mut dyn Engine) -> R,
) -> R {
    match a.as_tensor() {
        Some(t) => owned(t, e),
        None => read(a, e),
    }
}

/// Like [`route`] for two operands: the owned route needs both to be owned.
fn route2<R>(
    a: TensorRead<'_>,
    b: TensorRead<'_>,
    e: &mut dyn Engine,
    owned: impl FnOnce(&Tensor, &Tensor, &mut dyn Engine) -> R,
    read: impl FnOnce(TensorRead<'_>, TensorRead<'_>, &mut dyn Engine) -> R,
) -> R {
    match (a.as_tensor(), b.as_tensor()) {
        (Some(ta), Some(tb)) => owned(ta, tb, e),
        _ => read(a, b, e),
    }
}

fn is_complex(read: &TensorRead<'_>) -> bool {
    matches!(
        read.dtype(),
        tenferro_tensor::DType::C32 | tenferro_tensor::DType::C64
    )
}

// ---------------------------------------------------------------- svd / svdvals

fn svd_body(a: TensorRead<'_>, o: &SvdOptions, e: &mut dyn Engine) -> Res<Svd<Tensor>> {
    let (u, s, vh) = match o.shape {
        SvdShape::Thin if *o == SvdOptions::default() => route(
            a,
            e,
            |t, e| OwnedLinalg::svd(t, e),
            |r, e| ReadLinalg::svd_read(r, e),
        ),
        SvdShape::Thin => route(
            a,
            e,
            |t, e| OwnedLinalg::svd_with_options(t, *o, e),
            |r, e| ReadLinalg::svd_with_options_read(r, *o, e),
        ),
        SvdShape::Full => {
            if *o != SvdOptions::default().shape(SvdShape::Full) {
                return Err(Error::unsupported(
                    "svd",
                    "SvdShape::Full does not support a non-default gauge, derivative_eps or driver yet; use SvdShape::Thin or the default options",
                ));
            }
            route(
                a,
                e,
                |t, e| OwnedLinalg::svd_full(t, e),
                |r, e| ReadLinalg::svd_full_read(r, e),
            )
        }
    }?;
    Ok(Svd { u, s, vh })
}

pub(crate) fn svd<X: AsView + ?Sized>(
    a: &X,
    o: &SvdOptions,
    e: &mut dyn Engine,
) -> Res<Svd<Val<X>, Re<X>>>
where
    X::Repr: LinalgRepr,
{
    let r = svd_body(a.as_read(), o, e)?;
    Ok(Svd {
        u: val::<X>(r.u)?,
        s: re::<X>(r.s)?,
        vh: val::<X>(r.vh)?,
    })
}

fn svdvals_body(a: TensorRead<'_>, o: &SvdvalsOptions, e: &mut dyn Engine) -> Res<Tensor> {
    if o.driver == SvdDriver::Auto {
        return route(
            a,
            e,
            |t, e| OwnedLinalg::svdvals(t, e),
            |r, e| ReadLinalg::svdvals_read(r, e),
        );
    }
    if let Some(result) = lane::try_lane_svdvals(e, a.clone()) {
        return result;
    }
    with_linalg_backend(e, "svdvals", |backend| {
        backend.svd_values_with_driver_read(a, o.driver)
    })
}

pub(crate) fn svdvals<X: AsView + ?Sized>(
    a: &X,
    o: &SvdvalsOptions,
    e: &mut dyn Engine,
) -> Res<Re<X>>
where
    X::Repr: LinalgRepr,
{
    re::<X>(svdvals_body(a.as_read(), o, e)?)
}

// ------------------------------------------------------------------------- qr

fn qr_body(a: TensorRead<'_>, o: &QrOptions, e: &mut dyn Engine) -> Res<Qr<Tensor>> {
    let (q, r) = if *o == QrOptions::default() {
        route(
            a,
            e,
            |t, e| OwnedLinalg::qr(t, e),
            |r, e| ReadLinalg::qr_read(r, e),
        )
    } else {
        route(
            a,
            e,
            |t, e| OwnedLinalg::qr_with_options(t, *o, e),
            |r, e| ReadLinalg::qr_with_options_read(r, *o, e),
        )
    }?;
    Ok(Qr { q, r })
}

pub(crate) fn qr<X: AsView + ?Sized>(a: &X, o: &QrOptions, e: &mut dyn Engine) -> Res<Qr<Val<X>>>
where
    X::Repr: LinalgRepr,
{
    let r = qr_body(a.as_read(), o, e)?;
    Ok(Qr {
        q: val::<X>(r.q)?,
        r: val::<X>(r.r)?,
    })
}

fn householder_qr_body(a: TensorRead<'_>, e: &mut dyn Engine) -> Res<HouseholderQr<Tensor>> {
    route(
        a,
        e,
        |t, e| OwnedLinalg::householder_qr(t, e),
        |r, e| crate::tensor_ext::householder_qr_read(r, e),
    )
}

pub(crate) fn householder_qr<X: AsView + ?Sized>(
    a: &X,
    e: &mut dyn Engine,
) -> Res<HouseholderQr<Val<X>>>
where
    X::Repr: LinalgRepr,
{
    let r = householder_qr_body(a.as_read(), e)?;
    Ok(HouseholderQr {
        packed: val::<X>(r.packed)?,
        coeff: val::<X>(r.coeff)?,
    })
}

fn rank_revealing_qr_body(
    a: TensorRead<'_>,
    o: &RankRevealingQrOptions,
    e: &mut dyn Engine,
) -> Res<RankRevealingQrResult<Tensor>> {
    route(
        a,
        e,
        |t, e| OwnedLinalg::rank_revealing_qr(t, *o, e),
        |r, e| ReadLinalg::rank_revealing_qr_read(r, *o, e),
    )
}

pub(crate) fn rank_revealing_qr<X: AsView + ?Sized>(
    a: &X,
    o: &RankRevealingQrOptions,
    e: &mut dyn Engine,
) -> Res<RankRevealingQrResult<Val<X>, Ix<X>>>
where
    X::Repr: LinalgRepr,
{
    let r = rank_revealing_qr_body(a.as_read(), o, e)?;
    Ok(RankRevealingQrResult {
        q: val::<X>(r.q)?,
        r: val::<X>(r.r)?,
        column_permutation: ix::<X>(r.column_permutation)?,
        rank: ix::<X>(r.rank)?,
    })
}

// ------------------------------------------------------------------------- lu

fn lu_body(a: TensorRead<'_>, e: &mut dyn Engine) -> Res<Lu<Tensor>> {
    let (p, l, u, parity) = route(
        a,
        e,
        |t, e| OwnedLinalg::lu(t, e),
        |r, e| ReadLinalg::lu_read(r, e),
    )?;
    Ok(Lu { p, l, u, parity })
}

pub(crate) fn lu<X: AsView + ?Sized>(a: &X, e: &mut dyn Engine) -> Res<Lu<Val<X>>>
where
    X::Repr: LinalgRepr,
{
    let r = lu_body(a.as_read(), e)?;
    Ok(Lu {
        p: val::<X>(r.p)?,
        l: val::<X>(r.l)?,
        u: val::<X>(r.u)?,
        parity: val::<X>(r.parity)?,
    })
}

fn full_piv_lu_body(a: TensorRead<'_>, e: &mut dyn Engine) -> Res<FullPivLu<Tensor>> {
    let (p, l, u, q, parity) = route(
        a,
        e,
        |t, e| OwnedLinalg::full_piv_lu(t, e),
        |r, e| ReadLinalg::full_piv_lu_read(r, e),
    )?;
    Ok(FullPivLu { p, l, u, q, parity })
}

pub(crate) fn full_piv_lu<X: AsView + ?Sized>(
    a: &X,
    e: &mut dyn Engine,
) -> Res<FullPivLu<Val<X>, Re<X>>>
where
    X::Repr: LinalgRepr,
{
    let r = full_piv_lu_body(a.as_read(), e)?;
    // Both routes return `parity` in the real dtype (#2552 Q21), so the typed
    // complex call has a single static parity type.
    let parity = re::<X>(r.parity)?;
    Ok(FullPivLu {
        p: val::<X>(r.p)?,
        l: val::<X>(r.l)?,
        u: val::<X>(r.u)?,
        q: val::<X>(r.q)?,
        parity,
    })
}

fn full_piv_lu_truncated_body(
    a: TensorRead<'_>,
    o: &FullPivLuTruncation,
    e: &mut dyn Engine,
) -> Res<FullPivLuTruncated<Tensor>> {
    // One borrowed route for owned and borrowed operands alike: an owned tensor is a compact read,
    // and the route returns a real parity for every dtype.
    ReadLinalg::full_piv_lu_truncated_read(a, *o, e)
}

pub(crate) fn full_piv_lu_truncated<X: AsView + ?Sized>(
    a: &X,
    o: &FullPivLuTruncation,
    e: &mut dyn Engine,
) -> Res<FullPivLuTruncated<Val<X>, Re<X>, Ix<X>>>
where
    X::Repr: LinalgRepr,
{
    let r = full_piv_lu_truncated_body(a.as_read(), o, e)?;
    Ok(FullPivLuTruncated {
        p: val::<X>(r.p)?,
        l: val::<X>(r.l)?,
        u: val::<X>(r.u)?,
        q: val::<X>(r.q)?,
        parity: re::<X>(r.parity)?,
        rank: ix::<X>(r.rank)?,
    })
}

// ---------------------------------------------------------------------- solves

fn full_piv_lu_solve_body(a: TensorRead<'_>, b: TensorRead<'_>, e: &mut dyn Engine) -> Res<Tensor> {
    route2(
        a,
        b,
        e,
        |ta, tb, e| OwnedLinalg::full_piv_lu_solve(ta, tb, e),
        |ra, rb, e| ReadLinalg::full_piv_lu_solve_read(ra, rb, e),
    )
}

pub(crate) fn full_piv_lu_solve<X: AsView + ?Sized>(
    a: &X,
    b: &impl AsView<Repr = X::Repr>,
    e: &mut dyn Engine,
) -> Res<Val<X>>
where
    X::Repr: LinalgRepr,
{
    val::<X>(full_piv_lu_solve_body(a.as_read(), b.as_read(), e)?)
}

fn solve_body(a: TensorRead<'_>, b: TensorRead<'_>, e: &mut dyn Engine) -> Res<Tensor> {
    route2(
        a,
        b,
        e,
        |ta, tb, e| OwnedLinalg::solve(ta, tb, e),
        |ra, rb, e| ReadLinalg::solve_read(ra, rb, e),
    )
}

pub(crate) fn solve<X: AsView + ?Sized>(
    a: &X,
    b: &impl AsView<Repr = X::Repr>,
    e: &mut dyn Engine,
) -> Res<Val<X>>
where
    X::Repr: LinalgRepr,
{
    val::<X>(solve_body(a.as_read(), b.as_read(), e)?)
}

pub(crate) fn solve_into<X: AsView + ?Sized>(
    a: &X,
    b: &impl AsView<Repr = X::Repr>,
    e: &mut dyn Engine,
    dest: Dest<<X::Repr as Repr>::Write<'_>>,
) -> Res<()>
where
    X::Repr: LinalgRepr,
{
    // Rejected before `dest` is touched.
    let out = value_target::<X>("solve_into", dest)?;
    ReadLinalg::solve_read_into(a.as_read(), b.as_read(), out, e)
}

fn lstsq_body(a: TensorRead<'_>, b: TensorRead<'_>, e: &mut dyn Engine) -> Res<Tensor> {
    crate::tensor_ext::lstsq_read(a, b, e)
}

pub(crate) fn lstsq<X: AsView + ?Sized>(
    a: &X,
    b: &impl AsView<Repr = X::Repr>,
    e: &mut dyn Engine,
) -> Res<Val<X>>
where
    X::Repr: LinalgRepr,
{
    val::<X>(lstsq_body(a.as_read(), b.as_read(), e)?)
}

/// The former `(left_side, lower, transpose_a, unit_diagonal)` flags of `o`.
///
/// `MatOp::Adjoint` maps to `transpose_a = true`; on a complex matrix the
/// conjugate half is applied to the operand by the caller (see
/// [`triangular_solve_body`]) because the flag tuple itself cannot spell it.
pub(crate) fn triangular_flags(
    o: &TriangularSolveOptions,
    _complex: bool,
) -> Res<(bool, bool, bool, bool)> {
    let transpose_a = match o.op {
        MatOp::None => false,
        MatOp::Transpose | MatOp::Adjoint => true,
    };
    Ok((
        o.side == Side::Left,
        o.uplo == Uplo::Lower,
        transpose_a,
        o.diag == Diag::Unit,
    ))
}

fn triangular_solve_body(
    a: TensorRead<'_>,
    b: TensorRead<'_>,
    o: &TriangularSolveOptions,
    e: &mut dyn Engine,
) -> Res<Tensor> {
    let complex = is_complex(&a);
    let (left, lower, transpose, unit) = triangular_flags(o, complex)?;
    if complex && o.op == MatOp::Adjoint {
        // `A^H = conj(A)^T`: conjugate the operand, then let the transpose flag
        // read the transposed (now upper) triangle of the conjugate. Only the
        // selected triangle is read, so conjugating the other half is inert.
        let conjugated = e.conj_read(a)?;
        let conjugated = TensorRead::from_tensor(&conjugated);
        return route2(
            conjugated,
            b,
            e,
            |ta, tb, e| OwnedLinalg::triangular_solve(ta, tb, left, lower, transpose, unit, e),
            |ra, rb, e| ReadLinalg::triangular_solve_read(ra, rb, left, lower, transpose, unit, e),
        );
    }
    route2(
        a,
        b,
        e,
        |ta, tb, e| OwnedLinalg::triangular_solve(ta, tb, left, lower, transpose, unit, e),
        |ra, rb, e| ReadLinalg::triangular_solve_read(ra, rb, left, lower, transpose, unit, e),
    )
}

pub(crate) fn triangular_solve<X: AsView + ?Sized>(
    a: &X,
    b: &impl AsView<Repr = X::Repr>,
    o: &TriangularSolveOptions,
    e: &mut dyn Engine,
) -> Res<Val<X>>
where
    X::Repr: LinalgRepr,
{
    val::<X>(triangular_solve_body(a.as_read(), b.as_read(), o, e)?)
}

/// `A^H` of a matrix, for the upper Cholesky factor `u = l^H`.
pub(crate) fn conjugate_transpose_tensor(t: &Tensor, e: &mut dyn Engine) -> Res<Tensor> {
    let conjugated = e.conj_read(TensorRead::from_tensor(t))?;
    let mut perm: Vec<usize> = (0..conjugated.shape().len()).collect();
    perm.swap(0, 1);
    e.transpose_read(TensorRead::from_tensor(&conjugated), &perm)
}

fn cholesky_body(a: TensorRead<'_>, o: &CholeskyOptions, e: &mut dyn Engine) -> Res<Tensor> {
    let lower = route(
        a,
        e,
        |t, e| OwnedLinalg::cholesky(t, e),
        |r, e| ReadLinalg::cholesky_read(r, e),
    )?;
    match o.uplo {
        Uplo::Lower => Ok(lower),
        Uplo::Upper => conjugate_transpose_tensor(&lower, e),
    }
}

pub(crate) fn cholesky<X: AsView + ?Sized>(
    a: &X,
    o: &CholeskyOptions,
    e: &mut dyn Engine,
) -> Res<Val<X>>
where
    X::Repr: LinalgRepr,
{
    val::<X>(cholesky_body(a.as_read(), o, e)?)
}

// ------------------------------------------------------------------ eigensolvers

fn eig_body(a: TensorRead<'_>, e: &mut dyn Engine) -> Res<Eig<Tensor>> {
    let (values, vectors) = route(
        a,
        e,
        |t, e| OwnedLinalg::eig(t, e),
        |r, e| ReadLinalg::eig_read(r, e),
    )?;
    Ok(Eig { values, vectors })
}

pub(crate) fn eig<X: AsView + ?Sized>(a: &X, e: &mut dyn Engine) -> Res<Eig<Cx<X>>>
where
    X::Repr: LinalgRepr,
{
    let r = eig_body(a.as_read(), e)?;
    Ok(Eig {
        values: cx::<X>(r.values)?,
        vectors: cx::<X>(r.vectors)?,
    })
}

fn eigvals_body(a: TensorRead<'_>, e: &mut dyn Engine) -> Res<Tensor> {
    route(
        a,
        e,
        |t, e| OwnedLinalg::eigvals(t, e),
        |r, e| ReadLinalg::eigvals_read(r, e),
    )
}

pub(crate) fn eigvals<X: AsView + ?Sized>(a: &X, e: &mut dyn Engine) -> Res<Cx<X>>
where
    X::Repr: LinalgRepr,
{
    cx::<X>(eigvals_body(a.as_read(), e)?)
}

fn eigh_body(a: TensorRead<'_>, o: &EighOptions, e: &mut dyn Engine) -> Res<Eigh<Tensor>> {
    let (values, vectors) = if *o == EighOptions::default() {
        route(
            a,
            e,
            |t, e| OwnedLinalg::eigh(t, e),
            |r, e| ReadLinalg::eigh_read(r, e),
        )
    } else {
        route(
            a,
            e,
            |t, e| OwnedLinalg::eigh_with_options(t, *o, e),
            |r, e| ReadLinalg::eigh_with_options_read(r, *o, e),
        )
    }?;
    Ok(Eigh { values, vectors })
}

pub(crate) fn eigh<X: AsView + ?Sized>(
    a: &X,
    o: &EighOptions,
    e: &mut dyn Engine,
) -> Res<Eigh<Val<X>, Re<X>>>
where
    X::Repr: LinalgRepr,
{
    let r = eigh_body(a.as_read(), o, e)?;
    Ok(Eigh {
        values: re::<X>(r.values)?,
        vectors: val::<X>(r.vectors)?,
    })
}

fn eigvalsh_body(a: TensorRead<'_>, o: &EigvalshOptions, e: &mut dyn Engine) -> Res<Tensor> {
    if o.driver == EighDriver::Auto {
        return route(
            a,
            e,
            |t, e| OwnedLinalg::eigvalsh(t, e),
            |r, e| ReadLinalg::eigvalsh_read(r, e),
        );
    }
    if let Some(result) = lane::try_lane_eigvalsh(e, a.clone()) {
        return result;
    }
    with_linalg_backend(e, "eigvalsh", |backend| {
        backend.eigh_values_with_driver_read(a, o.driver)
    })
}

pub(crate) fn eigvalsh<X: AsView + ?Sized>(
    a: &X,
    o: &EigvalshOptions,
    e: &mut dyn Engine,
) -> Res<Re<X>>
where
    X::Repr: LinalgRepr,
{
    re::<X>(eigvalsh_body(a.as_read(), o, e)?)
}

// ------------------------------------------------------------- `_into` (overwrite)

/// Rejects a destination mode other than overwrite, before any destination is touched.
fn check_overwrite<W>(op: &'static str, dest: &Dest<W>) -> Res<()> {
    match dest.mode() {
        DestMode::Overwrite => Ok(()),
        mode => Err(Error::unsupported(
            op,
            format!("destination mode {mode:?} is not supported; {op} overwrites its destination"),
        )),
    }
}

/// The erased write target of a destination shaped like the input's own representation.
fn value_target<'a, X: AsView + ?Sized>(
    op: &'static str,
    dest: Dest<<X::Repr as Repr>::Write<'a>>,
) -> Res<TensorWrite<'a>>
where
    X::Repr: LinalgRepr,
{
    check_overwrite(op, &dest)?;
    let out = <X::Repr as Repr>::erase_write(dest.into_target());
    out.ensure_writable(op)?;
    Ok(out)
}

/// The erased write target of a destination for a real-valued output.
fn real_target<'a, X: AsView + ?Sized>(
    op: &'static str,
    dest: Dest<<X::Repr as LinalgRepr>::RealWrite<'a>>,
) -> Res<TensorWrite<'a>>
where
    X::Repr: LinalgRepr,
{
    check_overwrite(op, &dest)?;
    let out = <X::Repr as LinalgRepr>::erase_real_write(dest.into_target());
    out.ensure_writable(op)?;
    Ok(out)
}

/// The erased write target of a destination for an `i64` index output.
fn index_target<'a, X: AsView + ?Sized>(
    op: &'static str,
    dest: Dest<<<X::Repr as LinalgRepr>::IndexRepr as Repr>::Write<'a>>,
) -> Res<TensorWrite<'a>>
where
    X::Repr: LinalgRepr,
{
    check_overwrite(op, &dest)?;
    Ok(<<X::Repr as LinalgRepr>::IndexRepr as Repr>::erase_write(
        dest.into_target(),
    ))
}

/// The erased write target of a destination for a complex-valued output.
fn complex_target<'a, X: AsView + ?Sized>(
    op: &'static str,
    dest: Dest<<<X::Repr as LinalgRepr>::ComplexRepr as Repr>::Write<'a>>,
) -> Res<TensorWrite<'a>>
where
    X::Repr: LinalgRepr,
{
    check_overwrite(op, &dest)?;
    Ok(<<X::Repr as LinalgRepr>::ComplexRepr as Repr>::erase_write(
        dest.into_target(),
    ))
}

/// Validate one destination's shape, dtype, placement, writability and storage non-overlap
/// before any write.
fn validate_dest_metadata(
    op: &'static str,
    inputs: &[TensorRead<'_>],
    out: &TensorWrite<'_>,
    expected_shape: &[usize],
    expected_dtype: DType,
    expected_placement: &tenferro_tensor::Placement,
) -> Res<()> {
    validate_composite_destination_metadata(
        op,
        expected_shape,
        expected_dtype,
        inputs,
        out,
        Some(expected_placement),
    )
}

/// Validate that one destination is writable by the engine that will compute it.
fn validate_dest_residency(
    session: &mut dyn Engine,
    op: &'static str,
    out: &TensorWrite<'_>,
) -> Res<()> {
    validate_destination_residency(session, op, out, ClosingStep::Contraction).map(|_| ())
}

/// Validates a result-shaped destination against its result and the read inputs, then copies an
/// allocated result into it (the route of every option set that has no direct provider write).
fn copy_into(
    op: &'static str,
    result: &Tensor,
    out: TensorWrite<'_>,
    inputs: &[TensorRead<'_>],
    e: &mut dyn Engine,
) -> Res<()> {
    crate::provider::validate_result_destination(op, result, &out, inputs)?;
    e.copy_read_into(TensorRead::from_tensor(result), out)
}

#[allow(clippy::type_complexity)]
pub(crate) fn eig_into<X: AsView + ?Sized>(
    a: &X,
    e: &mut dyn Engine,
    dest: Eig<Dest<<<X::Repr as LinalgRepr>::ComplexRepr as Repr>::Write<'_>>>,
) -> Res<()>
where
    X::Repr: LinalgRepr,
{
    let values = complex_target::<X>("eig_into", dest.values)?;
    let vectors = complex_target::<X>("eig_into", dest.vectors)?;
    let input = a.as_read();
    ensure_float_or_complex("eig", input.dtype())?;
    crate::validation::validate_square_matrix("eig", input.shape())?;
    let mut values_shape = Vec::with_capacity(input.shape().len() - 1);
    values_shape.push(input.shape()[0]);
    values_shape.extend_from_slice(&input.shape()[2..]);
    let complex_dtype = complex_values_dtype(input.dtype());
    validate_dest_metadata(
        "eig_into",
        std::slice::from_ref(&input),
        &values,
        &values_shape,
        complex_dtype,
        input.placement(),
    )?;
    let vector_conflicts = [input.clone(), values.as_read()];
    validate_dest_metadata(
        "eig_into",
        &vector_conflicts,
        &vectors,
        input.shape(),
        complex_dtype,
        input.placement(),
    )?;
    validate_dest_residency(e, "eig_into", &values)?;
    validate_dest_residency(e, "eig_into", &vectors)?;
    let mut out = Eig { values, vectors };
    if with_cpu_engine(e, |_| ()).is_some() {
        let direct = with_cpu_engine(e, |cpu| {
            crate::cpu::backend::read_into::try_eig_direct(cpu, input.clone(), out)
        })
        .ok_or_else(|| {
            Error::runtime_state(
                "eig_into",
                "CPU execution session disappeared during dispatch",
            )
        })?;
        match direct? {
            None => return Ok(()),
            Some(remaining) => out = remaining,
        }
    }
    let r = eig_body(input.clone(), e)?;
    copy_into(
        "eig_into",
        &r.values,
        out.values,
        std::slice::from_ref(&input),
        e,
    )?;
    copy_into(
        "eig_into",
        &r.vectors,
        out.vectors,
        std::slice::from_ref(&input),
        e,
    )
}

#[allow(clippy::type_complexity)]
pub(crate) fn eigvals_into<X: AsView + ?Sized>(
    a: &X,
    e: &mut dyn Engine,
    dest: Dest<<<X::Repr as LinalgRepr>::ComplexRepr as Repr>::Write<'_>>,
) -> Res<()>
where
    X::Repr: LinalgRepr,
{
    let mut out = complex_target::<X>("eigvals_into", dest)?;
    let input = a.as_read();
    ensure_float_or_complex("eigvals", input.dtype())?;
    crate::validation::validate_square_matrix("eigvals", input.shape())?;
    let mut values_shape = Vec::with_capacity(input.shape().len() - 1);
    values_shape.push(input.shape()[0]);
    values_shape.extend_from_slice(&input.shape()[2..]);
    let complex_dtype = complex_values_dtype(input.dtype());
    validate_dest_metadata(
        "eigvals_into",
        std::slice::from_ref(&input),
        &out,
        &values_shape,
        complex_dtype,
        input.placement(),
    )?;
    validate_dest_residency(e, "eigvals_into", &out)?;
    if with_cpu_engine(e, |_| ()).is_some() {
        let direct = with_cpu_engine(e, |cpu| {
            crate::cpu::backend::read_into::try_eig_values_direct(cpu, input.clone(), out)
        })
        .ok_or_else(|| {
            Error::runtime_state(
                "eigvals_into",
                "CPU execution session disappeared during dispatch",
            )
        })?;
        match direct? {
            None => return Ok(()),
            Some(remaining) => out = remaining,
        }
    }
    let values = with_linalg_backend(e, "eigvals_into", |backend| match input.as_tensor() {
        Some(t) => backend.eig_values(t),
        None => backend.eig_values_read(input.clone()),
    })?;
    copy_into(
        "eigvals_into",
        &values,
        out,
        std::slice::from_ref(&input),
        e,
    )
}

#[allow(clippy::type_complexity)]
pub(crate) fn slogdet_into<X: AsView + ?Sized>(
    a: &X,
    e: &mut dyn Engine,
    dest: Slogdet<Dest<<X::Repr as Repr>::Write<'_>>, Dest<<X::Repr as LinalgRepr>::RealWrite<'_>>>,
) -> Res<()>
where
    X::Repr: LinalgRepr,
{
    let sign = value_target::<X>("slogdet_into", dest.sign)?;
    let log_abs_det = real_target::<X>("slogdet_into", dest.log_abs_det)?;
    let input = a.as_read();
    crate::validation::validate_square_matrix("slogdet", input.shape())?;
    ensure_float_or_complex("slogdet", input.dtype())?;
    let batch_shape = &input.shape()[2..];
    validate_dest_metadata(
        "slogdet_into",
        std::slice::from_ref(&input),
        &sign,
        batch_shape,
        input.dtype(),
        input.placement(),
    )?;
    let log_conflicts = [input.clone(), sign.as_read()];
    validate_dest_metadata(
        "slogdet_into",
        &log_conflicts,
        &log_abs_det,
        batch_shape,
        real_values_dtype(input.dtype()),
        input.placement(),
    )?;
    validate_dest_residency(e, "slogdet_into", &sign)?;
    validate_dest_residency(e, "slogdet_into", &log_abs_det)?;
    let r = slogdet_body(input.clone(), e)?;
    copy_into(
        "slogdet_into",
        &r.sign,
        sign,
        std::slice::from_ref(&input),
        e,
    )?;
    copy_into(
        "slogdet_into",
        &r.log_abs_det,
        log_abs_det,
        std::slice::from_ref(&input),
        e,
    )
}

pub(crate) fn det_into<X: AsView + ?Sized>(
    a: &X,
    e: &mut dyn Engine,
    dest: Dest<<X::Repr as Repr>::Write<'_>>,
) -> Res<()>
where
    X::Repr: LinalgRepr,
{
    let out = value_target::<X>("det_into", dest)?;
    let input = a.as_read();
    crate::validation::validate_square_matrix("det", input.shape())?;
    ensure_float_or_complex("det", input.dtype())?;
    let batch_shape = &input.shape()[2..];
    validate_dest_metadata(
        "det_into",
        std::slice::from_ref(&input),
        &out,
        batch_shape,
        input.dtype(),
        input.placement(),
    )?;
    validate_dest_residency(e, "det_into", &out)?;
    let r = det_body(input.clone(), e)?;
    copy_into("det_into", &r, out, std::slice::from_ref(&input), e)
}

pub(crate) fn norm_into<X: AsView + ?Sized>(
    a: &X,
    o: &NormOptions,
    e: &mut dyn Engine,
    dest: Dest<<X::Repr as LinalgRepr>::RealWrite<'_>>,
) -> Res<()>
where
    X::Repr: LinalgRepr,
{
    let out = real_target::<X>("norm_into", dest)?;
    let input = a.as_read();
    let _ = o.ord.to_ord()?;
    let dim = o.unsigned_axes(input.shape().len())?;
    ensure_float_or_complex("norm", input.dtype())?;
    let axes = dim.unwrap_or_else(|| (0..input.shape().len()).collect());
    tenferro_tensor::validate::validate_unique_axes("norm", "dim", input.shape().len(), &axes)?;
    let expected_shape = if o.keep_dims == KeepDims::Yes {
        let mut shape = input.shape().to_vec();
        for &axis in &axes {
            shape[axis] = 1;
        }
        shape
    } else {
        input
            .shape()
            .iter()
            .enumerate()
            .filter_map(|(axis, &extent)| (!axes.contains(&axis)).then_some(extent))
            .collect()
    };
    validate_dest_metadata(
        "norm_into",
        std::slice::from_ref(&input),
        &out,
        &expected_shape,
        real_values_dtype(input.dtype()),
        input.placement(),
    )?;
    validate_dest_residency(e, "norm_into", &out)?;
    let r = norm_body(input.clone(), o, e)?;
    copy_into("norm_into", &r, out, std::slice::from_ref(&input), e)
}

pub(crate) fn cholesky_into<X: AsView + ?Sized>(
    a: &X,
    o: &CholeskyOptions,
    e: &mut dyn Engine,
    dest: Dest<<X::Repr as Repr>::Write<'_>>,
) -> Res<()>
where
    X::Repr: LinalgRepr,
{
    let out = value_target::<X>("cholesky_into", dest)?;
    match o.uplo {
        Uplo::Lower => with_linalg_backend(e, "cholesky_into", |backend| {
            backend.cholesky_read_into(a.as_read(), out)
        }),
        // The upper factor is the conjugate transpose of the lower one; no provider writes it.
        Uplo::Upper => {
            let a_read = a.as_read();
            tenferro_tensor::backend::validate_read_into_destination(
                "cholesky_into",
                std::slice::from_ref(&a_read),
                &out,
            )?;
            let upper = cholesky_body(a_read.clone(), o, e)?;
            copy_into("cholesky_into", &upper, out, &[a_read], e)
        }
    }
}

#[allow(clippy::type_complexity)]
pub(crate) fn eigh_into<X: AsView + ?Sized>(
    a: &X,
    o: &EighOptions,
    e: &mut dyn Engine,
    dest: Eigh<Dest<<X::Repr as Repr>::Write<'_>>, Dest<<X::Repr as LinalgRepr>::RealWrite<'_>>>,
) -> Res<()>
where
    X::Repr: LinalgRepr,
{
    check_overwrite("eigh_into", &dest.values)?;
    check_overwrite("eigh_into", &dest.vectors)?;
    let out = Eigh {
        values: real_target::<X>("eigh_into", dest.values)?,
        vectors: value_target::<X>("eigh_into", dest.vectors)?,
    };
    let o = *o;
    with_linalg_backend(e, "eigh_into", |backend| {
        backend.eigh_read_into(a.as_read(), o, out)
    })
}

pub(crate) fn eigvalsh_into<X: AsView + ?Sized>(
    a: &X,
    o: &EigvalshOptions,
    e: &mut dyn Engine,
    dest: Dest<<X::Repr as LinalgRepr>::RealWrite<'_>>,
) -> Res<()>
where
    X::Repr: LinalgRepr,
{
    let out = real_target::<X>("eigvalsh_into", dest)?;
    let driver = o.driver;
    with_linalg_backend(e, "eigvalsh_into", |backend| {
        backend.eigh_values_read_into(a.as_read(), driver, out)
    })
}

#[allow(clippy::type_complexity)]
pub(crate) fn svd_into<X: AsView + ?Sized>(
    a: &X,
    o: &SvdOptions,
    e: &mut dyn Engine,
    dest: Svd<Dest<<X::Repr as Repr>::Write<'_>>, Dest<<X::Repr as LinalgRepr>::RealWrite<'_>>>,
) -> Res<()>
where
    X::Repr: LinalgRepr,
{
    check_overwrite("svd_into", &dest.u)?;
    check_overwrite("svd_into", &dest.s)?;
    check_overwrite("svd_into", &dest.vh)?;
    if o.shape == SvdShape::Full && *o != SvdOptions::default().shape(SvdShape::Full) {
        return Err(Error::unsupported(
            "svd_into",
            "SvdShape::Full does not support a non-default gauge, derivative_eps or driver yet; use SvdShape::Thin or the default options",
        ));
    }
    let out = Svd {
        u: value_target::<X>("svd_into", dest.u)?,
        s: real_target::<X>("svd_into", dest.s)?,
        vh: value_target::<X>("svd_into", dest.vh)?,
    };
    let o = *o;
    with_linalg_backend(e, "svd_into", |backend| {
        backend.svd_read_into(a.as_read(), o, out)
    })
}

pub(crate) fn svdvals_into<X: AsView + ?Sized>(
    a: &X,
    o: &SvdvalsOptions,
    e: &mut dyn Engine,
    dest: Dest<<X::Repr as LinalgRepr>::RealWrite<'_>>,
) -> Res<()>
where
    X::Repr: LinalgRepr,
{
    let out = real_target::<X>("svdvals_into", dest)?;
    let driver = o.driver;
    with_linalg_backend(e, "svdvals_into", |backend| {
        backend.svd_values_read_into(a.as_read(), driver, out)
    })
}

pub(crate) fn qr_into<X: AsView + ?Sized>(
    a: &X,
    o: &QrOptions,
    e: &mut dyn Engine,
    dest: Qr<Dest<<X::Repr as Repr>::Write<'_>>>,
) -> Res<()>
where
    X::Repr: LinalgRepr,
{
    check_overwrite("qr_into", &dest.q)?;
    check_overwrite("qr_into", &dest.r)?;
    let out = Qr {
        q: value_target::<X>("qr_into", dest.q)?,
        r: value_target::<X>("qr_into", dest.r)?,
    };
    let o = *o;
    with_linalg_backend(e, "qr_into", |backend| {
        backend.qr_read_into(a.as_read(), o, out)
    })
}

pub(crate) fn triangular_solve_into<X: AsView + ?Sized>(
    a: &X,
    b: &impl AsView<Repr = X::Repr>,
    o: &TriangularSolveOptions,
    e: &mut dyn Engine,
    dest: Dest<<X::Repr as Repr>::Write<'_>>,
) -> Res<()>
where
    X::Repr: LinalgRepr,
{
    let out = value_target::<X>("triangular_solve_into", dest)?;
    let (a, b) = (a.as_read(), b.as_read());
    let complex = is_complex(&a);
    if complex && o.op == MatOp::Adjoint {
        // The adjoint of a complex operand conjugates it first; no provider writes that case.
        tenferro_tensor::backend::validate_read_into_destination(
            "triangular_solve_into",
            &[a.clone(), b.clone()],
            &out,
        )?;
        let x = triangular_solve_body(a.clone(), b.clone(), o, e)?;
        return copy_into("triangular_solve_into", &x, out, &[a, b], e);
    }
    let (left, lower, transpose, unit) = triangular_flags(o, complex)?;
    with_linalg_backend(e, "triangular_solve_into", |backend| {
        backend.triangular_solve_read_into(a, b, left, lower, transpose, unit, out)
    })
}

pub(crate) fn lu_into<X: AsView + ?Sized>(
    a: &X,
    e: &mut dyn Engine,
    dest: Lu<Dest<<X::Repr as Repr>::Write<'_>>>,
) -> Res<()>
where
    X::Repr: LinalgRepr,
{
    check_overwrite("lu_into", &dest.p)?;
    check_overwrite("lu_into", &dest.l)?;
    check_overwrite("lu_into", &dest.u)?;
    check_overwrite("lu_into", &dest.parity)?;
    let out = Lu {
        p: value_target::<X>("lu_into", dest.p)?,
        l: value_target::<X>("lu_into", dest.l)?,
        u: value_target::<X>("lu_into", dest.u)?,
        parity: value_target::<X>("lu_into", dest.parity)?,
    };
    with_linalg_backend(e, "lu_into", |backend| {
        backend.lu_read_into(a.as_read(), out)
    })
}

#[allow(clippy::type_complexity)]
pub(crate) fn full_piv_lu_into<X: AsView + ?Sized>(
    a: &X,
    e: &mut dyn Engine,
    dest: FullPivLu<
        Dest<<X::Repr as Repr>::Write<'_>>,
        Dest<<X::Repr as LinalgRepr>::RealWrite<'_>>,
    >,
) -> Res<()>
where
    X::Repr: LinalgRepr,
{
    check_overwrite("full_piv_lu_into", &dest.p)?;
    check_overwrite("full_piv_lu_into", &dest.l)?;
    check_overwrite("full_piv_lu_into", &dest.u)?;
    check_overwrite("full_piv_lu_into", &dest.q)?;
    check_overwrite("full_piv_lu_into", &dest.parity)?;
    let out = FullPivLu {
        p: value_target::<X>("full_piv_lu_into", dest.p)?,
        l: value_target::<X>("full_piv_lu_into", dest.l)?,
        u: value_target::<X>("full_piv_lu_into", dest.u)?,
        q: value_target::<X>("full_piv_lu_into", dest.q)?,
        parity: real_target::<X>("full_piv_lu_into", dest.parity)?,
    };
    with_linalg_backend(e, "full_piv_lu_into", |backend| {
        backend.full_piv_lu_read_into(a.as_read(), out)
    })
}

#[allow(clippy::type_complexity)]
pub(crate) fn full_piv_lu_truncated_into<X: AsView + ?Sized>(
    a: &X,
    o: &FullPivLuTruncation,
    e: &mut dyn Engine,
    dest: FullPivLuTruncated<
        Dest<<X::Repr as Repr>::Write<'_>>,
        Dest<<X::Repr as LinalgRepr>::RealWrite<'_>>,
        Dest<<<X::Repr as LinalgRepr>::IndexRepr as Repr>::Write<'_>>,
    >,
) -> Res<()>
where
    X::Repr: LinalgRepr,
{
    check_overwrite("full_piv_lu_truncated_into", &dest.p)?;
    check_overwrite("full_piv_lu_truncated_into", &dest.l)?;
    check_overwrite("full_piv_lu_truncated_into", &dest.u)?;
    check_overwrite("full_piv_lu_truncated_into", &dest.q)?;
    check_overwrite("full_piv_lu_truncated_into", &dest.parity)?;
    check_overwrite("full_piv_lu_truncated_into", &dest.rank)?;
    let out = FullPivLuTruncated {
        p: value_target::<X>("full_piv_lu_truncated_into", dest.p)?,
        l: value_target::<X>("full_piv_lu_truncated_into", dest.l)?,
        u: value_target::<X>("full_piv_lu_truncated_into", dest.u)?,
        q: value_target::<X>("full_piv_lu_truncated_into", dest.q)?,
        parity: real_target::<X>("full_piv_lu_truncated_into", dest.parity)?,
        rank: index_target::<X>("full_piv_lu_truncated_into", dest.rank)?,
    };
    let o = *o;
    with_linalg_backend(e, "full_piv_lu_truncated_into", |backend| {
        backend.full_piv_lu_truncated_read_into(a.as_read(), o, out)
    })
}

#[allow(clippy::type_complexity)]
pub(crate) fn rank_revealing_qr_into<X: AsView + ?Sized>(
    a: &X,
    o: &RankRevealingQrOptions,
    e: &mut dyn Engine,
    dest: RankRevealingQrResult<
        Dest<<X::Repr as Repr>::Write<'_>>,
        Dest<<<X::Repr as LinalgRepr>::IndexRepr as Repr>::Write<'_>>,
    >,
) -> Res<()>
where
    X::Repr: LinalgRepr,
{
    check_overwrite("rank_revealing_qr_into", &dest.q)?;
    check_overwrite("rank_revealing_qr_into", &dest.r)?;
    check_overwrite("rank_revealing_qr_into", &dest.column_permutation)?;
    check_overwrite("rank_revealing_qr_into", &dest.rank)?;
    let out = RankRevealingQrResult {
        q: value_target::<X>("rank_revealing_qr_into", dest.q)?,
        r: value_target::<X>("rank_revealing_qr_into", dest.r)?,
        column_permutation: index_target::<X>("rank_revealing_qr_into", dest.column_permutation)?,
        rank: index_target::<X>("rank_revealing_qr_into", dest.rank)?,
    };
    let o = *o;
    with_linalg_backend(e, "rank_revealing_qr_into", |backend| {
        backend.rank_revealing_qr_read_into(a.as_read(), o, out)
    })
}

pub(crate) fn full_piv_lu_solve_into<X: AsView + ?Sized>(
    a: &X,
    b: &impl AsView<Repr = X::Repr>,
    e: &mut dyn Engine,
    dest: Dest<<X::Repr as Repr>::Write<'_>>,
) -> Res<()>
where
    X::Repr: LinalgRepr,
{
    let out = value_target::<X>("full_piv_lu_solve_into", dest)?;
    with_linalg_backend(e, "full_piv_lu_solve_into", |backend| {
        backend.full_piv_lu_solve_read_into(a.as_read(), b.as_read(), out)
    })
}

pub(crate) fn lstsq_into<X: AsView + ?Sized>(
    a: &X,
    b: &impl AsView<Repr = X::Repr>,
    e: &mut dyn Engine,
    dest: Dest<<X::Repr as Repr>::Write<'_>>,
) -> Res<()>
where
    X::Repr: LinalgRepr,
{
    let out = value_target::<X>("lstsq_into", dest)?;
    crate::tensor_ext::lstsq_read_into(a.as_read(), b.as_read(), out, e)
}

pub(crate) fn inv_into<X: AsView + ?Sized>(
    a: &X,
    e: &mut dyn Engine,
    dest: Dest<<X::Repr as Repr>::Write<'_>>,
) -> Res<()>
where
    X::Repr: LinalgRepr,
{
    let out = value_target::<X>("inv_into", dest)?;
    crate::tensor_ext::inv_read_into(a.as_read(), out, e)
}

pub(crate) fn pinv_into<X: AsView + ?Sized>(
    a: &X,
    o: &PinvOptions,
    e: &mut dyn Engine,
    dest: Dest<<X::Repr as Repr>::Write<'_>>,
) -> Res<()>
where
    X::Repr: LinalgRepr,
{
    let out = value_target::<X>("pinv_into", dest)?;
    crate::tensor_ext::pinv_read_into(a.as_read(), o.rtol, out, e)
}

// ------------------------------------------------------------ determinant family

fn slogdet_body(a: TensorRead<'_>, e: &mut dyn Engine) -> Res<Slogdet<Tensor>> {
    let (sign, log_abs_det) = route(
        a,
        e,
        |t, e| OwnedLinalg::slogdet(t, e),
        |r, e| ReadLinalg::slogdet_read(r, e),
    )?;
    Ok(Slogdet { sign, log_abs_det })
}

pub(crate) fn slogdet<X: AsView + ?Sized>(a: &X, e: &mut dyn Engine) -> Res<Slogdet<Val<X>, Re<X>>>
where
    X::Repr: LinalgRepr,
{
    let r = slogdet_body(a.as_read(), e)?;
    Ok(Slogdet {
        sign: val::<X>(r.sign)?,
        log_abs_det: re::<X>(r.log_abs_det)?,
    })
}

fn det_body(a: TensorRead<'_>, e: &mut dyn Engine) -> Res<Tensor> {
    route(
        a,
        e,
        |t, e| OwnedLinalg::det(t, e),
        |r, e| ReadLinalg::det_read(r, e),
    )
}

pub(crate) fn det<X: AsView + ?Sized>(a: &X, e: &mut dyn Engine) -> Res<Val<X>>
where
    X::Repr: LinalgRepr,
{
    val::<X>(det_body(a.as_read(), e)?)
}

fn inv_body(a: TensorRead<'_>, e: &mut dyn Engine) -> Res<Tensor> {
    route(
        a,
        e,
        |t, e| OwnedLinalg::inv(t, e),
        |r, e| ReadLinalg::inv_read(r, e),
    )
}

pub(crate) fn inv<X: AsView + ?Sized>(a: &X, e: &mut dyn Engine) -> Res<Val<X>>
where
    X::Repr: LinalgRepr,
{
    val::<X>(inv_body(a.as_read(), e)?)
}

fn pinv_body(a: TensorRead<'_>, o: &PinvOptions, e: &mut dyn Engine) -> Res<Tensor> {
    match o.rtol {
        None => route(
            a,
            e,
            |t, e| OwnedLinalg::pinv(t, e),
            |r, e| ReadLinalg::pinv_read(r, e),
        ),
        Some(rtol) => route(
            a,
            e,
            |t, e| OwnedLinalg::pinv_with_rtol(t, rtol, e),
            |r, e| ReadLinalg::pinv_with_rtol_read(r, rtol, e),
        ),
    }
}

pub(crate) fn pinv<X: AsView + ?Sized>(a: &X, o: &PinvOptions, e: &mut dyn Engine) -> Res<Val<X>>
where
    X::Repr: LinalgRepr,
{
    val::<X>(pinv_body(a.as_read(), o, e)?)
}

fn norm_body(a: TensorRead<'_>, o: &NormOptions, e: &mut dyn Engine) -> Res<Tensor> {
    let ord = o.ord.to_ord()?;
    let dim = o.unsigned_axes(a.shape().len())?;
    let keepdim = o.keep_dims == KeepDims::Yes;
    route(
        a,
        e,
        |t, e| OwnedLinalg::norm(t, ord, dim.as_deref(), keepdim, e),
        |r, e| ReadLinalg::norm_read(r, ord, dim.as_deref(), keepdim, e),
    )
}

pub(crate) fn norm<X: AsView + ?Sized>(a: &X, o: &NormOptions, e: &mut dyn Engine) -> Res<Re<X>>
where
    X::Repr: LinalgRepr,
{
    re::<X>(norm_body(a.as_read(), o, e)?)
}

fn outer_body(a: TensorRead<'_>, b: TensorRead<'_>, e: &mut dyn Engine) -> Res<Tensor> {
    let config = crate::validation::outer_dot_general_config(a.shape().len(), b.shape().len())?;
    e.dot_general_read(a, b, &config)
}

pub(crate) fn outer<X: AsView + ?Sized>(
    a: &X,
    b: &impl AsView<Repr = X::Repr>,
    e: &mut dyn Engine,
) -> Res<Val<X>>
where
    X::Repr: LinalgRepr,
{
    val::<X>(outer_body(a.as_read(), b.as_read(), e)?)
}
