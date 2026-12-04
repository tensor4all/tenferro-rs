//! The `_into` (overwrite) entries of cholesky, eigh, eigvalsh, svd, svdvals, triangular_solve
//! and qr (#2770): each writes what its allocating entry returns, never reads the destination,
//! and refuses a foreign destination mode before any destination is touched.

use num_complex::Complex64;
use tenferro_cpu::CpuEngine;
use tenferro_tensor::{Dest, ErrorKind, Tensor, TypedTensor};

use super::support::*;
use crate::{
    CholeskyOptions, Eigh, EighGauge, EighOptions, EigvalshOptions, LinalgOps, Qr, QrGauge,
    QrOptions, Svd, SvdOptions, SvdShape, SvdvalsOptions, TriangularSolveOptions, Uplo,
};

fn bits<T: tenferro_tensor::TensorScalar>(t: &TypedTensor<T>) -> TestResult<Vec<Vec<u64>>>
where
    T: Copy + Into<Complex64>,
{
    Ok(t.host_data()?
        .iter()
        .map(|&x| {
            let z: Complex64 = x.into();
            vec![z.re.to_bits(), z.im.to_bits()]
        })
        .collect())
}

/// One body for the real and the complex scalar: `$real` is the scalar of the spectra.
macro_rules! typed_into_matches_allocating {
    ($name:ident, $t:ty, $real:ty, $poison:expr, $rpoison:expr) => {
        #[test]
        fn $name() -> TestResult<()> {
            let mut e = CpuEngine::serial();
            let a = typed::<$t>(sq::<$t>())?;
            let tall = typed::<$t>(tall::<$t>())?;
            let b = typed::<$t>(rhs::<$t>())?;
            let poison = |shape: &[usize]| -> TestResult<TypedTensor<$t>> {
                let n = shape.iter().product();
                Ok(TypedTensor::from_vec_col_major(
                    shape.to_vec(),
                    vec![$poison; n],
                )?)
            };
            let rpoison = |shape: &[usize]| -> TestResult<TypedTensor<$real>> {
                let n = shape.iter().product();
                Ok(TypedTensor::from_vec_col_major(
                    shape.to_vec(),
                    vec![$rpoison; n],
                )?)
            };

            let want = a.cholesky(&mut e)?;
            let mut out = poison(&[2, 2])?;
            a.cholesky_into(
                &CholeskyOptions::default(),
                &mut e,
                Dest::overwrite(&mut out),
            )?;
            assert_eq!(bits(&out)?, bits(&want)?, "cholesky");

            let want = a.eigh(&mut e)?;
            let (mut values, mut vectors) = (rpoison(&[2])?, poison(&[2, 2])?);
            a.eigh_into(
                &EighOptions::default(),
                &mut e,
                Eigh {
                    values: Dest::overwrite(&mut values),
                    vectors: Dest::overwrite(&mut vectors),
                },
            )?;
            assert_eq!(values.host_data()?, want.values.host_data()?, "eigh values");
            assert_eq!(bits(&vectors)?, bits(&want.vectors)?, "eigh vectors");

            let want = a.eigvalsh(&mut e)?;
            let mut values = rpoison(&[2])?;
            a.eigvalsh_into(
                &EigvalshOptions::default(),
                &mut e,
                Dest::overwrite(&mut values),
            )?;
            assert_eq!(values.host_data()?, want.host_data()?, "eigvalsh");

            let want = tall.svd(&mut e)?;
            let (mut u, mut s, mut vh) = (poison(&[3, 2])?, rpoison(&[2])?, poison(&[2, 2])?);
            tall.svd_into(
                &SvdOptions::default(),
                &mut e,
                Svd {
                    u: Dest::overwrite(&mut u),
                    s: Dest::overwrite(&mut s),
                    vh: Dest::overwrite(&mut vh),
                },
            )?;
            assert_eq!(bits(&u)?, bits(&want.u)?, "svd u");
            assert_eq!(s.host_data()?, want.s.host_data()?, "svd s");
            assert_eq!(bits(&vh)?, bits(&want.vh)?, "svd vh");

            let want = tall.svdvals(&mut e)?;
            let mut s = rpoison(&[2])?;
            tall.svdvals_into(&SvdvalsOptions::default(), &mut e, Dest::overwrite(&mut s))?;
            assert_eq!(s.host_data()?, want.host_data()?, "svdvals");

            let want = tall.qr(&mut e)?;
            let (mut q, mut r) = (poison(&[3, 2])?, poison(&[2, 2])?);
            tall.qr_into(
                &QrOptions::default(),
                &mut e,
                Qr {
                    q: Dest::overwrite(&mut q),
                    r: Dest::overwrite(&mut r),
                },
            )?;
            assert_eq!(bits(&q)?, bits(&want.q)?, "qr q");
            assert_eq!(bits(&r)?, bits(&want.r)?, "qr r");

            let want = a.triangular_solve(&b, &mut e)?;
            let mut x = poison(&[2, 1])?;
            a.triangular_solve_into(
                &b,
                &TriangularSolveOptions::default(),
                &mut e,
                Dest::overwrite(&mut x),
            )?;
            assert_eq!(bits(&x)?, bits(&want)?, "triangular_solve");
            Ok(())
        }
    };
}

typed_into_matches_allocating!(
    typed_f64_into_entries_match_the_allocating_entries,
    f64,
    f64,
    f64::NAN,
    f64::NAN
);
typed_into_matches_allocating!(
    typed_complex64_into_entries_match_the_allocating_entries,
    Complex64,
    f64,
    Complex64::new(f64::NAN, f64::NAN),
    f64::NAN
);

#[test]
fn options_without_a_direct_provider_write_still_match_the_allocating_entries() -> TestResult<()> {
    let mut e = CpuEngine::serial();
    let a = tensor::<Complex64>(sq::<Complex64>())?;
    let tall = tensor::<Complex64>(tall::<Complex64>())?;
    let nan = |shape: &[usize], complex: bool| -> TestResult<Tensor> {
        let n: usize = shape.iter().product();
        Ok(if complex {
            Tensor::from_vec_col_major(shape.to_vec(), vec![Complex64::new(f64::NAN, f64::NAN); n])?
        } else {
            Tensor::from_vec_col_major(shape.to_vec(), vec![f64::NAN; n])?
        })
    };

    // The upper Cholesky factor is the conjugate transpose of the lower one.
    let upper = CholeskyOptions::default().uplo(Uplo::Upper);
    let want = a.cholesky_with(&upper, &mut e)?;
    let mut out = nan(&[2, 2], true)?;
    a.cholesky_into(&upper, &mut e, Dest::overwrite(&mut out))?;
    assert_eq!(tensor_bits(&out)?, tensor_bits(&want)?);

    // A gauge rewrites the factors after the provider ran.
    let gauge = EighOptions::default().gauge(EighGauge::CanonicalPivot);
    let want = a.eigh_with(&gauge, &mut e)?;
    let (mut values, mut vectors) = (nan(&[2], false)?, nan(&[2, 2], true)?);
    a.eigh_into(
        &gauge,
        &mut e,
        Eigh {
            values: Dest::overwrite(&mut values),
            vectors: Dest::overwrite(&mut vectors),
        },
    )?;
    assert_eq!(tensor_bits(&values)?, tensor_bits(&want.values)?);
    assert_eq!(tensor_bits(&vectors)?, tensor_bits(&want.vectors)?);

    let qr_gauge = QrOptions::default().gauge(QrGauge::PositiveDiagonal);
    let want = tall.qr_with(&qr_gauge, &mut e)?;
    let (mut q, mut r) = (nan(&[3, 2], true)?, nan(&[2, 2], true)?);
    tall.qr_into(
        &qr_gauge,
        &mut e,
        Qr {
            q: Dest::overwrite(&mut q),
            r: Dest::overwrite(&mut r),
        },
    )?;
    assert_eq!(tensor_bits(&q)?, tensor_bits(&want.q)?);
    assert_eq!(tensor_bits(&r)?, tensor_bits(&want.r)?);

    // The full-matrices SVD has bigger factors than the thin one.
    let full = SvdOptions::default().shape(SvdShape::Full);
    let want = tall.svd_with(&full, &mut e)?;
    let (mut u, mut s, mut vh) = (nan(&[3, 3], true)?, nan(&[2], false)?, nan(&[2, 2], true)?);
    tall.svd_into(
        &full,
        &mut e,
        Svd {
            u: Dest::overwrite(&mut u),
            s: Dest::overwrite(&mut s),
            vh: Dest::overwrite(&mut vh),
        },
    )?;
    assert_eq!(tensor_bits(&u)?, tensor_bits(&want.u)?);
    assert_eq!(tensor_bits(&s)?, tensor_bits(&want.s)?);
    assert_eq!(tensor_bits(&vh)?, tensor_bits(&want.vh)?);

    // The adjoint of a complex triangle conjugates the operand first.
    let b = tensor::<Complex64>(rhs::<Complex64>())?;
    let adjoint = TriangularSolveOptions::default().op(crate::MatOp::Adjoint);
    let want = a.triangular_solve_with(&b, &adjoint, &mut e)?;
    let mut x = nan(&[2, 1], true)?;
    a.triangular_solve_into(&b, &adjoint, &mut e, Dest::overwrite(&mut x))?;
    assert_eq!(tensor_bits(&x)?, tensor_bits(&want)?);
    Ok(())
}

#[test]
fn an_empty_operand_takes_the_copy_route() -> TestResult<()> {
    let mut e = CpuEngine::serial();
    let a = Tensor::from_vec_col_major(vec![0, 0], Vec::<f64>::new())?;
    let mut out = Tensor::from_vec_col_major(vec![0, 0], Vec::<f64>::new())?;
    a.cholesky_into(
        &CholeskyOptions::default(),
        &mut e,
        Dest::overwrite(&mut out),
    )?;
    assert_eq!(out.shape(), &[0, 0]);
    Ok(())
}

#[test]
fn a_destination_of_the_wrong_shape_or_mode_is_refused_before_any_write() -> TestResult<()> {
    let mut e = CpuEngine::serial();
    let a = tensor::<f64>(sq::<f64>())?;
    let sentinel = vec![7.5_f64; 4];
    let make = |shape: Vec<usize>, data: Vec<f64>| Tensor::from_vec_col_major(shape, data);

    // A destination that does not have the factor's shape.
    let mut wrong = make(vec![4, 1], sentinel.clone())?;
    let err = a
        .cholesky_into(
            &CholeskyOptions::default(),
            &mut e,
            Dest::overwrite(&mut wrong),
        )
        .expect_err("wrong shape");
    assert!(matches!(err.kind(), ErrorKind::Validation(_)), "{err}");
    assert_eq!(wrong.as_slice::<f64>()?, &sentinel[..]);

    // A foreign mode on any one destination leaves every destination untouched.
    let (mut values, mut vectors) = (
        make(vec![2], vec![7.5; 2])?,
        make(vec![2, 2], sentinel.clone())?,
    );
    let err = a
        .eigh_into(
            &EighOptions::default(),
            &mut e,
            Eigh {
                values: Dest::overwrite(&mut values),
                vectors: Dest::accumulate(&mut vectors),
            },
        )
        .expect_err("accumulate");
    assert_eq!(err.kind(), ErrorKind::Unsupported, "{err}");
    assert_eq!(values.as_slice::<f64>()?, &[7.5, 7.5]);
    assert_eq!(vectors.as_slice::<f64>()?, &sentinel[..]);

    let mut out = make(vec![2], vec![7.5; 2])?;
    let err = a
        .eigvalsh_into(
            &EigvalshOptions::default(),
            &mut e,
            Dest::scaled(&mut out, 2.0, 0.0),
        )
        .expect_err("scaled");
    assert_eq!(err.kind(), ErrorKind::Unsupported, "{err}");
    assert_eq!(out.as_slice::<f64>()?, &[7.5, 7.5]);
    Ok(())
}
