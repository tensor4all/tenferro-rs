//! The `_into` (overwrite) entries of the linalg registry (#2770, #3366): each writes what its
//! allocating entry returns, never reads the destination, preflights every destination before the
//! first write, and refuses a foreign destination mode before any destination is touched.

use num_complex::{Complex32, Complex64};
use tenferro_cpu::CpuEngine;
use tenferro_tensor::{
    BackendStorageHandle, Dest, DotGeneralConfig, ErrorKind, MemoryKind, Placement, StorageBuffer,
    StridedSliceSpec, Tensor, TensorDot, TensorRead, TensorStructural, TensorView, TensorViewMut,
    TensorWrite, TypedTensor, TypedTensorViewMut,
};

use super::support::*;
use crate::{
    CholeskyOptions, Eigh, EighGauge, EighOptions, EigvalshOptions, FullPivLu, FullPivLuTruncated,
    FullPivLuTruncation, LinalgOps, Lu, Qr, QrGauge, QrOptions, RankRevealingQrOptions,
    RankRevealingQrResult, Svd, SvdOptions, SvdShape, SvdvalsOptions, TriangularSolveOptions, Uplo,
};

fn bits<T: tenferro_tensor::TensorScalar + Copy + Into<Complex64>>(
    t: &TypedTensor<T>,
) -> TestResult<Vec<Vec<u64>>> {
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

            let ipoison = |shape: &[usize]| -> TestResult<TypedTensor<i64>> {
                let n = shape.iter().product();
                Ok(TypedTensor::from_vec_col_major(
                    shape.to_vec(),
                    vec![-99_i64; n],
                )?)
            };

            let want = tall.lu(&mut e)?;
            let (mut p, mut l, mut u, mut parity) = (
                poison(&[3, 3])?,
                poison(&[3, 2])?,
                poison(&[2, 2])?,
                poison(&[])?,
            );
            tall.lu_into(
                &mut e,
                Lu {
                    p: Dest::overwrite(&mut p),
                    l: Dest::overwrite(&mut l),
                    u: Dest::overwrite(&mut u),
                    parity: Dest::overwrite(&mut parity),
                },
            )?;
            assert_eq!(bits(&p)?, bits(&want.p)?, "lu p");
            assert_eq!(bits(&l)?, bits(&want.l)?, "lu l");
            assert_eq!(bits(&u)?, bits(&want.u)?, "lu u");
            assert_eq!(bits(&parity)?, bits(&want.parity)?, "lu parity");

            let want = tall.full_piv_lu(&mut e)?;
            let (mut p, mut l, mut u, mut q, mut parity) = (
                poison(&[3, 3])?,
                poison(&[3, 2])?,
                poison(&[2, 2])?,
                poison(&[2, 2])?,
                rpoison(&[])?,
            );
            tall.full_piv_lu_into(
                &mut e,
                FullPivLu {
                    p: Dest::overwrite(&mut p),
                    l: Dest::overwrite(&mut l),
                    u: Dest::overwrite(&mut u),
                    q: Dest::overwrite(&mut q),
                    parity: Dest::overwrite(&mut parity),
                },
            )?;
            assert_eq!(bits(&p)?, bits(&want.p)?, "full_piv_lu p");
            assert_eq!(bits(&l)?, bits(&want.l)?, "full_piv_lu l");
            assert_eq!(bits(&u)?, bits(&want.u)?, "full_piv_lu u");
            assert_eq!(bits(&q)?, bits(&want.q)?, "full_piv_lu q");
            assert_eq!(
                parity.host_data()?,
                want.parity.host_data()?,
                "full_piv_lu parity"
            );

            let trunc = FullPivLuTruncation::default().rel_tol(1.0e-10);
            let want = tall.full_piv_lu_truncated_with(&trunc, &mut e)?;
            let (mut p, mut l, mut u, mut q, mut parity, mut rank) = (
                poison(&[3, 3])?,
                poison(&[3, 2])?,
                poison(&[2, 2])?,
                poison(&[2, 2])?,
                rpoison(&[])?,
                ipoison(&[])?,
            );
            tall.full_piv_lu_truncated_into(
                &trunc,
                &mut e,
                FullPivLuTruncated {
                    p: Dest::overwrite(&mut p),
                    l: Dest::overwrite(&mut l),
                    u: Dest::overwrite(&mut u),
                    q: Dest::overwrite(&mut q),
                    parity: Dest::overwrite(&mut parity),
                    rank: Dest::overwrite(&mut rank),
                },
            )?;
            assert_eq!(bits(&p)?, bits(&want.p)?, "full_piv_lu_truncated p");
            assert_eq!(bits(&l)?, bits(&want.l)?, "full_piv_lu_truncated l");
            assert_eq!(bits(&u)?, bits(&want.u)?, "full_piv_lu_truncated u");
            assert_eq!(bits(&q)?, bits(&want.q)?, "full_piv_lu_truncated q");
            assert_eq!(
                parity.host_data()?,
                want.parity.host_data()?,
                "full_piv_lu_truncated parity"
            );
            assert_eq!(
                rank.host_data()?,
                want.rank.host_data()?,
                "full_piv_lu_truncated rank"
            );

            let rrqr_opts = RankRevealingQrOptions::default().rtol(1.0e-10);
            let want = tall.rank_revealing_qr_with(&rrqr_opts, &mut e)?;
            let (mut q, mut r, mut perm, mut rank) = (
                poison(&[3, 2])?,
                poison(&[2, 2])?,
                ipoison(&[2])?,
                ipoison(&[])?,
            );
            tall.rank_revealing_qr_into(
                &rrqr_opts,
                &mut e,
                RankRevealingQrResult {
                    q: Dest::overwrite(&mut q),
                    r: Dest::overwrite(&mut r),
                    column_permutation: Dest::overwrite(&mut perm),
                    rank: Dest::overwrite(&mut rank),
                },
            )?;
            assert_eq!(bits(&q)?, bits(&want.q)?, "rrqr q");
            assert_eq!(bits(&r)?, bits(&want.r)?, "rrqr r");
            assert_eq!(
                perm.host_data()?,
                want.column_permutation.host_data()?,
                "rrqr perm"
            );
            assert_eq!(rank.host_data()?, want.rank.host_data()?, "rrqr rank");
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

fn matmul_2d(engine: &mut CpuEngine, lhs: &Tensor, rhs: &Tensor) -> TestResult<Tensor> {
    let config = DotGeneralConfig {
        lhs_contracting_dims: [1].as_slice().into(),
        rhs_contracting_dims: [0].as_slice().into(),
        lhs_batch_dims: [].as_slice().into(),
        rhs_batch_dims: [].as_slice().into(),
    };
    Ok(engine.dot_general_read(
        TensorRead::from_tensor(lhs),
        TensorRead::from_tensor(rhs),
        &config,
    )?)
}

fn transpose_2d(engine: &mut CpuEngine, a: &Tensor) -> TestResult<Tensor> {
    Ok(engine.transpose_read(TensorRead::from_tensor(a), &[1, 0])?)
}

fn assert_tensors_close(actual: &Tensor, expected: &Tensor, tol: f64) -> TestResult<()> {
    assert_eq!(actual.shape(), expected.shape());
    assert_eq!(actual.dtype(), expected.dtype());
    match actual.dtype() {
        tenferro_tensor::DType::F64 => {
            for (&a, &b) in actual
                .as_slice::<f64>()?
                .iter()
                .zip(expected.as_slice::<f64>()?)
            {
                assert!((a - b).abs() <= tol, "f64 diff: {a} vs {b}");
            }
        }
        tenferro_tensor::DType::F32 => {
            for (&a, &b) in actual
                .as_slice::<f32>()?
                .iter()
                .zip(expected.as_slice::<f32>()?)
            {
                assert!((a - b).abs() <= tol as f32, "f32 diff: {a} vs {b}");
            }
        }
        tenferro_tensor::DType::C64 => {
            for (&a, &b) in actual
                .as_slice::<Complex64>()?
                .iter()
                .zip(expected.as_slice::<Complex64>()?)
            {
                assert!((a - b).norm() <= tol, "c64 diff: {a:?} vs {b:?}");
            }
        }
        tenferro_tensor::DType::C32 => {
            for (&a, &b) in actual
                .as_slice::<Complex32>()?
                .iter()
                .zip(expected.as_slice::<Complex32>()?)
            {
                assert!((a - b).norm() <= tol as f32, "c32 diff: {a:?} vs {b:?}");
            }
        }
        other => return Err(format!("unexpected dtype {other:?}").into()),
    }
    Ok(())
}

fn permute_columns_f64(a: &Tensor, perm: &[i64]) -> TestResult<Tensor> {
    let (m, n) = (a.shape()[0], a.shape()[1]);
    let src = a.as_slice::<f64>()?;
    let mut data = Vec::with_capacity(m * n);
    for &col in perm {
        let col = usize::try_from(col)?;
        data.extend_from_slice(&src[col * m..(col + 1) * m]);
    }
    Ok(Tensor::from_vec_col_major(vec![m, n], data)?)
}

fn permute_columns_c64(a: &Tensor, perm: &[i64]) -> TestResult<Tensor> {
    let (m, n) = (a.shape()[0], a.shape()[1]);
    let src = a.as_slice::<Complex64>()?;
    let mut data = Vec::with_capacity(m * n);
    for &col in perm {
        let col = usize::try_from(col)?;
        data.extend_from_slice(&src[col * m..(col + 1) * m]);
    }
    Ok(Tensor::from_vec_col_major(vec![m, n], data)?)
}

fn nan_tensor(shape: &[usize], dtype: tenferro_tensor::DType) -> TestResult<Tensor> {
    let n: usize = shape.iter().product();
    Ok(match dtype {
        tenferro_tensor::DType::F32 => {
            Tensor::from_vec_col_major(shape.to_vec(), vec![f32::NAN; n])?
        }
        tenferro_tensor::DType::F64 => {
            Tensor::from_vec_col_major(shape.to_vec(), vec![f64::NAN; n])?
        }
        tenferro_tensor::DType::C32 => {
            Tensor::from_vec_col_major(shape.to_vec(), vec![Complex32::new(f32::NAN, f32::NAN); n])?
        }
        tenferro_tensor::DType::C64 => {
            Tensor::from_vec_col_major(shape.to_vec(), vec![Complex64::new(f64::NAN, f64::NAN); n])?
        }
        tenferro_tensor::DType::I64 => {
            Tensor::from_vec_col_major(shape.to_vec(), vec![-77_i64; n])?
        }
        other => return Err(format!("unsupported test dtype {other:?}").into()),
    })
}

#[test]
fn lu_and_rrqr_into_cover_tall_wide_singular_complex_and_reconstruction() -> TestResult<()> {
    let mut e = CpuEngine::serial();

    let f64_cases: [(&str, Vec<usize>, Vec<f64>, i64); 3] = [
        (
            "tall_3x2",
            vec![3, 2],
            vec![1.0, 2.0, -1.0, 3.0, 0.5, 4.0],
            2,
        ),
        (
            "wide_2x3",
            vec![2, 3],
            vec![2.0, 1.0, -3.0, 4.0, 0.5, 2.5],
            2,
        ),
        (
            "singular_rank1_3x3",
            vec![3, 3],
            vec![1.0, 2.0, 3.0, 2.0, 4.0, 6.0, -1.0, -2.0, -3.0],
            1,
        ),
    ];

    for (label, shape, data, expected_rank) in f64_cases {
        let (m, n) = (shape[0], shape[1]);
        let k = m.min(n);
        let a = Tensor::from_vec_col_major(shape, data)?;

        // Partial-pivot LU: P * A == L * U.
        let want_lu = a.lu(&mut e)?;
        let (mut p, mut l, mut u, mut parity) = (
            nan_tensor(&[m, m], tenferro_tensor::DType::F64)?,
            nan_tensor(&[m, k], tenferro_tensor::DType::F64)?,
            nan_tensor(&[k, n], tenferro_tensor::DType::F64)?,
            nan_tensor(&[], tenferro_tensor::DType::F64)?,
        );
        a.lu_into(
            &mut e,
            Lu {
                p: Dest::overwrite(&mut p),
                l: Dest::overwrite(&mut l),
                u: Dest::overwrite(&mut u),
                parity: Dest::overwrite(&mut parity),
            },
        )?;
        assert_eq!(tensor_bits(&p)?, tensor_bits(&want_lu.p)?, "{label} lu p");
        assert_eq!(tensor_bits(&l)?, tensor_bits(&want_lu.l)?, "{label} lu l");
        assert_eq!(tensor_bits(&u)?, tensor_bits(&want_lu.u)?, "{label} lu u");
        assert_eq!(
            tensor_bits(&parity)?,
            tensor_bits(&want_lu.parity)?,
            "{label} lu parity"
        );
        let pa = matmul_2d(&mut e, &p, &a)?;
        let lu = matmul_2d(&mut e, &l, &u)?;
        assert_tensors_close(&pa, &lu, 1.0e-12)?;

        // Complete-pivot LU: P * A * Q^T == L * U.
        let want_full = a.full_piv_lu(&mut e)?;
        let (mut p, mut l, mut u, mut q, mut parity) = (
            nan_tensor(&[m, m], tenferro_tensor::DType::F64)?,
            nan_tensor(&[m, k], tenferro_tensor::DType::F64)?,
            nan_tensor(&[k, n], tenferro_tensor::DType::F64)?,
            nan_tensor(&[n, n], tenferro_tensor::DType::F64)?,
            nan_tensor(&[], tenferro_tensor::DType::F64)?,
        );
        a.full_piv_lu_into(
            &mut e,
            FullPivLu {
                p: Dest::overwrite(&mut p),
                l: Dest::overwrite(&mut l),
                u: Dest::overwrite(&mut u),
                q: Dest::overwrite(&mut q),
                parity: Dest::overwrite(&mut parity),
            },
        )?;
        assert_eq!(tensor_bits(&p)?, tensor_bits(&want_full.p)?);
        assert_eq!(tensor_bits(&l)?, tensor_bits(&want_full.l)?);
        assert_eq!(tensor_bits(&u)?, tensor_bits(&want_full.u)?);
        assert_eq!(tensor_bits(&q)?, tensor_bits(&want_full.q)?);
        assert_eq!(tensor_bits(&parity)?, tensor_bits(&want_full.parity)?);
        let qt = transpose_2d(&mut e, &q)?;
        let pa = matmul_2d(&mut e, &p, &a)?;
        let paqt = matmul_2d(&mut e, &pa, &qt)?;
        let lu = matmul_2d(&mut e, &l, &u)?;
        assert_tensors_close(&paqt, &lu, 1.0e-12)?;

        // Truncated complete-pivot LU with rel_tol over NaN-poisoned storage:
        // verify zero-filled unused factor tails beyond rank and exact reconstruction.
        let opts = FullPivLuTruncation::default().rel_tol(1.0e-10);
        let want_tr = a.full_piv_lu_truncated_with(&opts, &mut e)?;
        let (mut p, mut l, mut u, mut q, mut parity, mut rank) = (
            nan_tensor(&[m, m], tenferro_tensor::DType::F64)?,
            nan_tensor(&[m, k], tenferro_tensor::DType::F64)?,
            nan_tensor(&[k, n], tenferro_tensor::DType::F64)?,
            nan_tensor(&[n, n], tenferro_tensor::DType::F64)?,
            nan_tensor(&[], tenferro_tensor::DType::F64)?,
            nan_tensor(&[], tenferro_tensor::DType::I64)?,
        );
        a.full_piv_lu_truncated_into(
            &opts,
            &mut e,
            FullPivLuTruncated {
                p: Dest::overwrite(&mut p),
                l: Dest::overwrite(&mut l),
                u: Dest::overwrite(&mut u),
                q: Dest::overwrite(&mut q),
                parity: Dest::overwrite(&mut parity),
                rank: Dest::overwrite(&mut rank),
            },
        )?;
        assert_eq!(rank.as_slice::<i64>()?, &[expected_rank], "{label} rank");
        assert_eq!(tensor_bits(&l)?, tensor_bits(&want_tr.l)?);
        assert_eq!(tensor_bits(&u)?, tensor_bits(&want_tr.u)?);
        let r_usize = usize::try_from(expected_rank)?;
        let l_slice = l.as_slice::<f64>()?;
        for col in r_usize..k {
            for row in 0..m {
                assert_eq!(
                    l_slice[row + col * m],
                    0.0,
                    "{label}: unused L tail ({row},{col}) must be zero"
                );
            }
        }
        let u_slice = u.as_slice::<f64>()?;
        for col in 0..n {
            for row in r_usize..k {
                assert_eq!(
                    u_slice[row + col * k],
                    0.0,
                    "{label}: unused U tail ({row},{col}) must be zero"
                );
            }
        }
        let qt = transpose_2d(&mut e, &q)?;
        let pa = matmul_2d(&mut e, &p, &a)?;
        let paqt = matmul_2d(&mut e, &pa, &qt)?;
        let lu = matmul_2d(&mut e, &l, &u)?;
        assert_tensors_close(&paqt, &lu, 1.0e-12)?;

        // Rank-revealing QR: Q * R == A[:, perm] and rank matches expected_rank.
        let rrqr_opts = RankRevealingQrOptions::default().rtol(1.0e-10);
        let want_rrqr = a.rank_revealing_qr_with(&rrqr_opts, &mut e)?;
        let (mut q, mut r, mut perm, mut rank) = (
            nan_tensor(&[m, k], tenferro_tensor::DType::F64)?,
            nan_tensor(&[k, n], tenferro_tensor::DType::F64)?,
            nan_tensor(&[n], tenferro_tensor::DType::I64)?,
            nan_tensor(&[], tenferro_tensor::DType::I64)?,
        );
        a.rank_revealing_qr_into(
            &rrqr_opts,
            &mut e,
            RankRevealingQrResult {
                q: Dest::overwrite(&mut q),
                r: Dest::overwrite(&mut r),
                column_permutation: Dest::overwrite(&mut perm),
                rank: Dest::overwrite(&mut rank),
            },
        )?;
        assert_eq!(
            rank.as_slice::<i64>()?,
            &[expected_rank],
            "{label} rrqr rank"
        );
        assert_eq!(tensor_bits(&q)?, tensor_bits(&want_rrqr.q)?);
        assert_eq!(tensor_bits(&r)?, tensor_bits(&want_rrqr.r)?);
        assert_eq!(
            perm.as_slice::<i64>()?,
            want_rrqr.column_permutation.as_slice::<i64>()?
        );
        let qr = matmul_2d(&mut e, &q, &r)?;
        let a_perm = permute_columns_f64(&a, perm.as_slice::<i64>()?)?;
        assert_tensors_close(&qr, &a_perm, 1.0e-12)?;
    }

    // Explicit max_rank < min(m, n) and max_rank == 0 capacities on a 3 x 2 matrix.
    let tall = Tensor::from_vec_col_major(vec![3, 2], vec![1.0_f64, 2.0, -1.0, 3.0, 0.5, 4.0])?;
    for (cap, opts) in [
        (1_usize, FullPivLuTruncation::default().max_rank(1)),
        (0_usize, FullPivLuTruncation::default().max_rank(0)),
    ] {
        let want = tall.full_piv_lu_truncated_with(&opts, &mut e)?;
        let (mut p, mut l, mut u, mut q, mut parity, mut rank) = (
            nan_tensor(&[3, 3], tenferro_tensor::DType::F64)?,
            nan_tensor(&[3, cap], tenferro_tensor::DType::F64)?,
            nan_tensor(&[cap, 2], tenferro_tensor::DType::F64)?,
            nan_tensor(&[2, 2], tenferro_tensor::DType::F64)?,
            nan_tensor(&[], tenferro_tensor::DType::F64)?,
            nan_tensor(&[], tenferro_tensor::DType::I64)?,
        );
        tall.full_piv_lu_truncated_into(
            &opts,
            &mut e,
            FullPivLuTruncated {
                p: Dest::overwrite(&mut p),
                l: Dest::overwrite(&mut l),
                u: Dest::overwrite(&mut u),
                q: Dest::overwrite(&mut q),
                parity: Dest::overwrite(&mut parity),
                rank: Dest::overwrite(&mut rank),
            },
        )?;
        assert_eq!(rank.as_slice::<i64>()?, &[cap as i64]);
        assert_eq!(tensor_bits(&p)?, tensor_bits(&want.p)?);
        assert_eq!(tensor_bits(&l)?, tensor_bits(&want.l)?);
        assert_eq!(tensor_bits(&u)?, tensor_bits(&want.u)?);
        assert_eq!(tensor_bits(&q)?, tensor_bits(&want.q)?);
        assert_eq!(tensor_bits(&parity)?, tensor_bits(&want.parity)?);
    }

    // Complex wide 2 x 3 rank-1 matrix: verify real parity for full_piv_lu(_truncated)
    // and complex reconstruction for lu, full_piv_lu_truncated and rank_revealing_qr.
    let c_wide = Tensor::from_vec_col_major(
        vec![2, 3],
        vec![
            Complex64::new(1.0, 1.0),
            Complex64::new(2.0, -1.0),
            Complex64::new(0.0, 2.0),
            Complex64::new(1.0, 2.0),
            Complex64::new(-1.0, 1.0),
            Complex64::new(-2.0, -1.0),
        ],
    )?;
    let (mut p, mut l, mut u, mut parity) = (
        nan_tensor(&[2, 2], tenferro_tensor::DType::C64)?,
        nan_tensor(&[2, 2], tenferro_tensor::DType::C64)?,
        nan_tensor(&[2, 3], tenferro_tensor::DType::C64)?,
        nan_tensor(&[], tenferro_tensor::DType::C64)?,
    );
    c_wide.lu_into(
        &mut e,
        Lu {
            p: Dest::overwrite(&mut p),
            l: Dest::overwrite(&mut l),
            u: Dest::overwrite(&mut u),
            parity: Dest::overwrite(&mut parity),
        },
    )?;
    let pc = matmul_2d(&mut e, &p, &c_wide)?;
    let lu_c = matmul_2d(&mut e, &l, &u)?;
    assert_tensors_close(&pc, &lu_c, 1.0e-12)?;

    let (mut q, mut r, mut perm, mut rank) = (
        nan_tensor(&[2, 2], tenferro_tensor::DType::C64)?,
        nan_tensor(&[2, 3], tenferro_tensor::DType::C64)?,
        nan_tensor(&[3], tenferro_tensor::DType::I64)?,
        nan_tensor(&[], tenferro_tensor::DType::I64)?,
    );
    let rrqr_pos = RankRevealingQrOptions::default()
        .gauge(QrGauge::PositiveDiagonal)
        .rtol(1.0e-10);
    let want_c_rrqr = c_wide.rank_revealing_qr_with(&rrqr_pos, &mut e)?;
    c_wide.rank_revealing_qr_into(
        &rrqr_pos,
        &mut e,
        RankRevealingQrResult {
            q: Dest::overwrite(&mut q),
            r: Dest::overwrite(&mut r),
            column_permutation: Dest::overwrite(&mut perm),
            rank: Dest::overwrite(&mut rank),
        },
    )?;
    assert_eq!(tensor_bits(&q)?, tensor_bits(&want_c_rrqr.q)?);
    assert_eq!(tensor_bits(&r)?, tensor_bits(&want_c_rrqr.r)?);
    assert_eq!(rank.as_slice::<i64>()?, want_c_rrqr.rank.as_slice::<i64>()?);
    let qr = matmul_2d(&mut e, &q, &r)?;
    let c_perm = permute_columns_c64(&c_wide, perm.as_slice::<i64>()?)?;
    assert_tensors_close(&qr, &c_perm, 1.0e-12)?;

    // Batched truncated LU with heterogeneous ranks [2, 1] over NaN-poisoned storage.
    let batched = Tensor::from_vec_col_major(
        vec![2, 2, 2],
        vec![
            4.0_f64, 1.0, 2.0, 3.0, // full rank 2
            1.0, 2.0, 2.0, 4.0, // rank 1
        ],
    )?;
    let b_opts = FullPivLuTruncation::default().rel_tol(1.0e-10);
    let want_b = batched.full_piv_lu_truncated_with(&b_opts, &mut e)?;
    let (mut p, mut l, mut u, mut q, mut parity, mut rank) = (
        nan_tensor(&[2, 2, 2], tenferro_tensor::DType::F64)?,
        nan_tensor(&[2, 2, 2], tenferro_tensor::DType::F64)?,
        nan_tensor(&[2, 2, 2], tenferro_tensor::DType::F64)?,
        nan_tensor(&[2, 2, 2], tenferro_tensor::DType::F64)?,
        nan_tensor(&[2], tenferro_tensor::DType::F64)?,
        nan_tensor(&[2], tenferro_tensor::DType::I64)?,
    );
    batched.full_piv_lu_truncated_into(
        &b_opts,
        &mut e,
        FullPivLuTruncated {
            p: Dest::overwrite(&mut p),
            l: Dest::overwrite(&mut l),
            u: Dest::overwrite(&mut u),
            q: Dest::overwrite(&mut q),
            parity: Dest::overwrite(&mut parity),
            rank: Dest::overwrite(&mut rank),
        },
    )?;
    assert_eq!(rank.as_slice::<i64>()?, &[2, 1]);
    assert_eq!(tensor_bits(&l)?, tensor_bits(&want_b.l)?);
    assert_eq!(tensor_bits(&u)?, tensor_bits(&want_b.u)?);
    // Batch item 1 has rank 1, so column 1 of its L (indices 6, 7) and row 1 of its U (indices 5, 7) are 0.
    let l_data = l.as_slice::<f64>()?;
    assert_eq!((l_data[6], l_data[7]), (0.0, 0.0));
    let u_data = u.as_slice::<f64>()?;
    assert_eq!((u_data[5], u_data[7]), (0.0, 0.0));
    Ok(())
}

#[test]
fn lu_and_rrqr_into_same_device_copy_routes_match_allocating() -> TestResult<()> {
    let mut e = CpuEngine::serial();
    let base = typed::<f64>(tall::<f64>())?;
    let neg_view = base
        .as_view()
        .slice_view(&[StridedSliceSpec::reverse(), StridedSliceSpec::reverse()])?;
    let neg = TensorRead::from_view(TensorView::F64(neg_view));

    // Negative-stride input forces the same-device full-result copy route for all four ops.
    let want_lu = neg.lu(&mut e)?;
    let (mut p, mut l, mut u, mut parity) = (
        nan_tensor(&[3, 3], tenferro_tensor::DType::F64)?,
        nan_tensor(&[3, 2], tenferro_tensor::DType::F64)?,
        nan_tensor(&[2, 2], tenferro_tensor::DType::F64)?,
        nan_tensor(&[], tenferro_tensor::DType::F64)?,
    );
    neg.lu_into(
        &mut e,
        Lu {
            p: Dest::overwrite(&mut p),
            l: Dest::overwrite(&mut l),
            u: Dest::overwrite(&mut u),
            parity: Dest::overwrite(&mut parity),
        },
    )?;
    assert_eq!(tensor_bits(&p)?, tensor_bits(&want_lu.p)?);
    assert_eq!(tensor_bits(&l)?, tensor_bits(&want_lu.l)?);
    assert_eq!(tensor_bits(&u)?, tensor_bits(&want_lu.u)?);
    assert_eq!(tensor_bits(&parity)?, tensor_bits(&want_lu.parity)?);

    let want_full = neg.full_piv_lu(&mut e)?;
    let (mut p, mut l, mut u, mut q, mut parity) = (
        nan_tensor(&[3, 3], tenferro_tensor::DType::F64)?,
        nan_tensor(&[3, 2], tenferro_tensor::DType::F64)?,
        nan_tensor(&[2, 2], tenferro_tensor::DType::F64)?,
        nan_tensor(&[2, 2], tenferro_tensor::DType::F64)?,
        nan_tensor(&[], tenferro_tensor::DType::F64)?,
    );
    neg.full_piv_lu_into(
        &mut e,
        FullPivLu {
            p: Dest::overwrite(&mut p),
            l: Dest::overwrite(&mut l),
            u: Dest::overwrite(&mut u),
            q: Dest::overwrite(&mut q),
            parity: Dest::overwrite(&mut parity),
        },
    )?;
    assert_eq!(tensor_bits(&p)?, tensor_bits(&want_full.p)?);
    assert_eq!(tensor_bits(&q)?, tensor_bits(&want_full.q)?);
    assert_eq!(tensor_bits(&parity)?, tensor_bits(&want_full.parity)?);

    let trunc = FullPivLuTruncation::default().rel_tol(1.0e-10);
    let want_tr = neg.full_piv_lu_truncated_with(&trunc, &mut e)?;
    let (mut p, mut l, mut u, mut q, mut parity, mut rank) = (
        nan_tensor(&[3, 3], tenferro_tensor::DType::F64)?,
        nan_tensor(&[3, 2], tenferro_tensor::DType::F64)?,
        nan_tensor(&[2, 2], tenferro_tensor::DType::F64)?,
        nan_tensor(&[2, 2], tenferro_tensor::DType::F64)?,
        nan_tensor(&[], tenferro_tensor::DType::F64)?,
        nan_tensor(&[], tenferro_tensor::DType::I64)?,
    );
    neg.full_piv_lu_truncated_into(
        &trunc,
        &mut e,
        FullPivLuTruncated {
            p: Dest::overwrite(&mut p),
            l: Dest::overwrite(&mut l),
            u: Dest::overwrite(&mut u),
            q: Dest::overwrite(&mut q),
            parity: Dest::overwrite(&mut parity),
            rank: Dest::overwrite(&mut rank),
        },
    )?;
    assert_eq!(rank.as_slice::<i64>()?, want_tr.rank.as_slice::<i64>()?);
    assert_eq!(tensor_bits(&u)?, tensor_bits(&want_tr.u)?);

    let rrqr_opts = RankRevealingQrOptions::default().rtol(1.0e-10);
    let want_rrqr = neg.rank_revealing_qr_with(&rrqr_opts, &mut e)?;
    let (mut q, mut r, mut perm, mut rank) = (
        nan_tensor(&[3, 2], tenferro_tensor::DType::F64)?,
        nan_tensor(&[2, 2], tenferro_tensor::DType::F64)?,
        nan_tensor(&[2], tenferro_tensor::DType::I64)?,
        nan_tensor(&[], tenferro_tensor::DType::I64)?,
    );
    neg.rank_revealing_qr_into(
        &rrqr_opts,
        &mut e,
        RankRevealingQrResult {
            q: Dest::overwrite(&mut q),
            r: Dest::overwrite(&mut r),
            column_permutation: Dest::overwrite(&mut perm),
            rank: Dest::overwrite(&mut rank),
        },
    )?;
    assert_eq!(tensor_bits(&q)?, tensor_bits(&want_rrqr.q)?);
    assert_eq!(tensor_bits(&r)?, tensor_bits(&want_rrqr.r)?);
    assert_eq!(
        perm.as_slice::<i64>()?,
        want_rrqr.column_permutation.as_slice::<i64>()?
    );
    assert_eq!(rank.as_slice::<i64>()?, want_rrqr.rank.as_slice::<i64>()?);

    // Empty operand `[0, 3]` also runs through the same-device copy route.
    let empty = Tensor::from_vec_col_major(vec![0, 3], Vec::<f64>::new())?;
    let (mut p, mut l, mut u, mut q, mut parity, mut rank) = (
        Tensor::from_vec_col_major(vec![0, 0], Vec::<f64>::new())?,
        Tensor::from_vec_col_major(vec![0, 0], Vec::<f64>::new())?,
        Tensor::from_vec_col_major(vec![0, 3], Vec::<f64>::new())?,
        nan_tensor(&[3, 3], tenferro_tensor::DType::F64)?,
        nan_tensor(&[], tenferro_tensor::DType::F64)?,
        nan_tensor(&[], tenferro_tensor::DType::I64)?,
    );
    empty.full_piv_lu_truncated_into(
        &FullPivLuTruncation::default(),
        &mut e,
        FullPivLuTruncated {
            p: Dest::overwrite(&mut p),
            l: Dest::overwrite(&mut l),
            u: Dest::overwrite(&mut u),
            q: Dest::overwrite(&mut q),
            parity: Dest::overwrite(&mut parity),
            rank: Dest::overwrite(&mut rank),
        },
    )?;
    assert_eq!(parity.as_slice::<f64>()?, &[1.0]);
    assert_eq!(rank.as_slice::<i64>()?, &[0]);
    Ok(())
}

#[test]
fn lu_and_rrqr_into_preflight_invalid_last_field_leaves_every_output_untouched() -> TestResult<()> {
    let mut e = CpuEngine::serial();
    let a = tensor::<f64>(tall::<f64>())?;
    let sentinel = |shape: &[usize], fill: f64| -> TestResult<Tensor> {
        let n: usize = shape.iter().product();
        Ok(Tensor::from_vec_col_major(shape.to_vec(), vec![fill; n])?)
    };
    let isentinel = |shape: &[usize], fill: i64| -> TestResult<Tensor> {
        let n: usize = shape.iter().product();
        Ok(Tensor::from_vec_col_major(shape.to_vec(), vec![fill; n])?)
    };

    // 1. lu_into: wrong shape on last field (`parity`) leaves p, l, u untouched.
    let (mut p, mut l, mut u, mut bad_parity) = (
        sentinel(&[3, 3], 11.0)?,
        sentinel(&[3, 2], 12.0)?,
        sentinel(&[2, 2], 13.0)?,
        sentinel(&[2], 14.0)?,
    );
    let err = a
        .lu_into(
            &mut e,
            Lu {
                p: Dest::overwrite(&mut p),
                l: Dest::overwrite(&mut l),
                u: Dest::overwrite(&mut u),
                parity: Dest::overwrite(&mut bad_parity),
            },
        )
        .expect_err("lu_into bad parity shape");
    assert!(matches!(err.kind(), ErrorKind::Validation(_)), "{err}");
    assert!(p.as_slice::<f64>()?.iter().all(|&x| x == 11.0));
    assert!(l.as_slice::<f64>()?.iter().all(|&x| x == 12.0));
    assert!(u.as_slice::<f64>()?.iter().all(|&x| x == 13.0));
    assert!(bad_parity.as_slice::<f64>()?.iter().all(|&x| x == 14.0));

    // lu_into: foreign DestMode on last field leaves p, l, u, parity untouched.
    let mut good_parity = sentinel(&[], 14.0)?;
    let err = a
        .lu_into(
            &mut e,
            Lu {
                p: Dest::overwrite(&mut p),
                l: Dest::overwrite(&mut l),
                u: Dest::overwrite(&mut u),
                parity: Dest::accumulate(&mut good_parity),
            },
        )
        .expect_err("lu_into accumulate parity");
    assert_eq!(err.kind(), ErrorKind::Unsupported, "{err}");
    assert!(p.as_slice::<f64>()?.iter().all(|&x| x == 11.0));
    assert_eq!(good_parity.as_slice::<f64>()?, &[14.0]);

    // 2. full_piv_lu_into: complex input requires REAL parity, so Complex64 parity fails preflight.
    let ca = tensor::<Complex64>(tall::<Complex64>())?;
    let cfill = Complex64::new(3.5, -2.5);
    let csentinel = |shape: &[usize]| -> TestResult<Tensor> {
        let n: usize = shape.iter().product();
        Ok(Tensor::from_vec_col_major(shape.to_vec(), vec![cfill; n])?)
    };
    let (mut cp, mut cl, mut cu, mut cq, mut bad_c_parity) = (
        csentinel(&[3, 3])?,
        csentinel(&[3, 2])?,
        csentinel(&[2, 2])?,
        csentinel(&[2, 2])?,
        csentinel(&[])?,
    );
    let err = ca
        .full_piv_lu_into(
            &mut e,
            FullPivLu {
                p: Dest::overwrite(&mut cp),
                l: Dest::overwrite(&mut cl),
                u: Dest::overwrite(&mut cu),
                q: Dest::overwrite(&mut cq),
                parity: Dest::overwrite(&mut bad_c_parity),
            },
        )
        .expect_err("full_piv_lu_into complex parity dtype mismatch");
    assert!(matches!(err.kind(), ErrorKind::Validation(_)), "{err}");
    assert!(cp.as_slice::<Complex64>()?.iter().all(|&x| x == cfill));
    assert!(cl.as_slice::<Complex64>()?.iter().all(|&x| x == cfill));
    assert!(cu.as_slice::<Complex64>()?.iter().all(|&x| x == cfill));
    assert!(cq.as_slice::<Complex64>()?.iter().all(|&x| x == cfill));
    assert_eq!(bad_c_parity.as_slice::<Complex64>()?, &[cfill]);

    // 3. full_piv_lu_truncated_into: wrong last field (`rank` dtype f64 instead of i64)
    // and wrong capacity (`l` sized k=2 when max_rank=1) leave every earlier output untouched.
    let (mut p, mut l, mut u, mut q, mut parity, mut bad_rank) = (
        sentinel(&[3, 3], 21.0)?,
        sentinel(&[3, 2], 22.0)?,
        sentinel(&[2, 2], 23.0)?,
        sentinel(&[2, 2], 24.0)?,
        sentinel(&[], 25.0)?,
        sentinel(&[], 26.0)?,
    );
    let err = a
        .full_piv_lu_truncated_into(
            &FullPivLuTruncation::default(),
            &mut e,
            FullPivLuTruncated {
                p: Dest::overwrite(&mut p),
                l: Dest::overwrite(&mut l),
                u: Dest::overwrite(&mut u),
                q: Dest::overwrite(&mut q),
                parity: Dest::overwrite(&mut parity),
                rank: Dest::overwrite(&mut bad_rank),
            },
        )
        .expect_err("full_piv_lu_truncated_into bad rank dtype");
    assert!(matches!(err.kind(), ErrorKind::Validation(_)), "{err}");
    assert!(p.as_slice::<f64>()?.iter().all(|&x| x == 21.0));
    assert!(l.as_slice::<f64>()?.iter().all(|&x| x == 22.0));
    assert!(u.as_slice::<f64>()?.iter().all(|&x| x == 23.0));
    assert!(q.as_slice::<f64>()?.iter().all(|&x| x == 24.0));
    assert_eq!(parity.as_slice::<f64>()?, &[25.0]);
    assert_eq!(bad_rank.as_slice::<f64>()?, &[26.0]);

    let mut good_rank = isentinel(&[], 99)?;
    let err = a
        .full_piv_lu_truncated_into(
            &FullPivLuTruncation::default().max_rank(1),
            &mut e,
            FullPivLuTruncated {
                p: Dest::overwrite(&mut p),
                l: Dest::overwrite(&mut l),
                u: Dest::overwrite(&mut u),
                q: Dest::overwrite(&mut q),
                parity: Dest::overwrite(&mut parity),
                rank: Dest::overwrite(&mut good_rank),
            },
        )
        .expect_err("full_piv_lu_truncated_into mismatched capacity");
    assert!(matches!(err.kind(), ErrorKind::Validation(_)), "{err}");
    assert!(p.as_slice::<f64>()?.iter().all(|&x| x == 21.0));
    assert_eq!(good_rank.as_slice::<i64>()?, &[99]);

    // Invalid tolerance leaves every destination untouched.
    let err = a
        .full_piv_lu_truncated_into(
            &FullPivLuTruncation::default().rel_tol(-1.0),
            &mut e,
            FullPivLuTruncated {
                p: Dest::overwrite(&mut p),
                l: Dest::overwrite(&mut l),
                u: Dest::overwrite(&mut u),
                q: Dest::overwrite(&mut q),
                parity: Dest::overwrite(&mut parity),
                rank: Dest::overwrite(&mut good_rank),
            },
        )
        .expect_err("full_piv_lu_truncated_into negative rel_tol");
    assert!(matches!(err.kind(), ErrorKind::Validation(_)), "{err}");
    assert!(p.as_slice::<f64>()?.iter().all(|&x| x == 21.0));
    assert_eq!(good_rank.as_slice::<i64>()?, &[99]);

    // 4. rank_revealing_qr_into: invalid last field (`rank` shape, scaled mode, device placement),
    // invalid option, non-finite input, input overlap, and lane refusal leave every output untouched.
    let (mut rq, mut rr, mut rperm, mut bad_rrank) = (
        sentinel(&[3, 2], 31.0)?,
        sentinel(&[2, 2], 32.0)?,
        isentinel(&[2], 33)?,
        isentinel(&[2], 34)?,
    );
    let err = a
        .rank_revealing_qr_into(
            &RankRevealingQrOptions::default(),
            &mut e,
            RankRevealingQrResult {
                q: Dest::overwrite(&mut rq),
                r: Dest::overwrite(&mut rr),
                column_permutation: Dest::overwrite(&mut rperm),
                rank: Dest::overwrite(&mut bad_rrank),
            },
        )
        .expect_err("rank_revealing_qr_into bad rank shape");
    assert!(matches!(err.kind(), ErrorKind::Validation(_)), "{err}");
    assert!(rq.as_slice::<f64>()?.iter().all(|&x| x == 31.0));
    assert!(rr.as_slice::<f64>()?.iter().all(|&x| x == 32.0));
    assert_eq!(rperm.as_slice::<i64>()?, &[33, 33]);
    assert_eq!(bad_rrank.as_slice::<i64>()?, &[34, 34]);

    let mut good_rrank = isentinel(&[], 35)?;
    let err = a
        .rank_revealing_qr_into(
            &RankRevealingQrOptions::default(),
            &mut e,
            RankRevealingQrResult {
                q: Dest::overwrite(&mut rq),
                r: Dest::overwrite(&mut rr),
                column_permutation: Dest::overwrite(&mut rperm),
                rank: Dest::scaled(&mut good_rrank, 1.0, 0.0),
            },
        )
        .expect_err("rank_revealing_qr_into scaled rank");
    assert_eq!(err.kind(), ErrorKind::Unsupported, "{err}");
    assert!(rq.as_slice::<f64>()?.iter().all(|&x| x == 31.0));
    assert_eq!(good_rrank.as_slice::<i64>()?, &[35]);

    // Device placement mismatch on the last field.
    let mut device_rank = Tensor::from_typed(TypedTensor::<i64>::from_buffer_col_major(
        vec![],
        StorageBuffer::Backend(Box::new(BackendStorageHandle::<i64>::new_with_len(11, 1))),
        Placement {
            memory_kind: MemoryKind::Device,
            device: None,
            cpu_affinity: None,
        },
    )?);
    let err = a
        .rank_revealing_qr_into(
            &RankRevealingQrOptions::default(),
            &mut e,
            RankRevealingQrResult {
                q: Dest::overwrite(&mut rq),
                r: Dest::overwrite(&mut rr),
                column_permutation: Dest::overwrite(&mut rperm),
                rank: Dest::overwrite(&mut device_rank),
            },
        )
        .expect_err("rank_revealing_qr_into device rank placement");
    assert!(matches!(err.kind(), ErrorKind::Validation(_)), "{err}");
    assert!(rq.as_slice::<f64>()?.iter().all(|&x| x == 31.0));
    assert_eq!(rperm.as_slice::<i64>()?, &[33, 33]);

    // Non-finite input must fail before writing on both Raw (direct) and PositiveDiagonal (copy).
    let non_finite =
        Tensor::from_vec_col_major(vec![3, 2], vec![1.0, f64::NAN, 3.0, 4.0, 5.0, 6.0])?;
    for gauge in [QrGauge::Raw, QrGauge::PositiveDiagonal] {
        let err = non_finite
            .rank_revealing_qr_into(
                &RankRevealingQrOptions::default().gauge(gauge),
                &mut e,
                RankRevealingQrResult {
                    q: Dest::overwrite(&mut rq),
                    r: Dest::overwrite(&mut rr),
                    column_permutation: Dest::overwrite(&mut rperm),
                    rank: Dest::overwrite(&mut good_rrank),
                },
            )
            .expect_err("rank_revealing_qr_into non-finite input");
        assert_eq!(err.kind(), ErrorKind::NumericalFailure, "{err}");
        assert!(rq.as_slice::<f64>()?.iter().all(|&x| x == 31.0));
        assert!(rr.as_slice::<f64>()?.iter().all(|&x| x == 32.0));
        assert_eq!(rperm.as_slice::<i64>()?, &[33, 33]);
        assert_eq!(good_rrank.as_slice::<i64>()?, &[35]);
    }

    // Input-destination storage overlap: backing slice shared between input and `q`.
    let mut backing = vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0];
    let ptr = backing.as_ptr();
    // SAFETY: read-only slice aliases `backing` only to test the overlap guard, which rejects
    // before any write occurs; no mutation happens through either handle.
    let shared_in = unsafe { std::slice::from_raw_parts(ptr, 6) };
    let in_view = tenferro_tensor::TypedTensorView::from_col_major(&[3, 2], shared_in)?;
    let q_mut = TypedTensorViewMut::from_col_major(&[3, 2], &mut backing)?;
    let err = TensorRead::from_view(TensorView::F64(in_view))
        .rank_revealing_qr_into(
            &RankRevealingQrOptions::default(),
            &mut e,
            RankRevealingQrResult {
                q: Dest::overwrite(TensorWrite::from_view(TensorViewMut::F64(q_mut))),
                r: Dest::overwrite(&mut rr),
                column_permutation: Dest::overwrite(&mut rperm),
                rank: Dest::overwrite(&mut good_rrank),
            },
        )
        .expect_err("rank_revealing_qr_into overlapping q");
    assert!(matches!(err.kind(), ErrorKind::Validation(_)), "{err}");
    assert_eq!(backing, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    assert!(rr.as_slice::<f64>()?.iter().all(|&x| x == 32.0));

    // Lane engine returns Unsupported without touching any destination.
    let mut pools = [tenferro_cpu::BufferPool::new()];
    let lane_res = e.with_lanes(&[1], &mut pools, |_, lane| {
        let mut lp = Tensor::from_vec_col_major(vec![3, 3], vec![21.0_f64; 9])?;
        let mut ll = Tensor::from_vec_col_major(vec![3, 2], vec![22.0_f64; 6])?;
        let mut lu = Tensor::from_vec_col_major(vec![2, 2], vec![23.0_f64; 4])?;
        let mut lpar = Tensor::from_vec_col_major(vec![], vec![24.0_f64])?;
        let err = a
            .lu_into(
                lane,
                Lu {
                    p: Dest::overwrite(&mut lp),
                    l: Dest::overwrite(&mut ll),
                    u: Dest::overwrite(&mut lu),
                    parity: Dest::overwrite(&mut lpar),
                },
            )
            .expect_err("lu_into in lane");
        assert_eq!(err.kind(), ErrorKind::Unsupported, "{err}");
        assert!(lp.as_slice::<f64>()?.iter().all(|&x| x == 21.0));
        assert!(ll.as_slice::<f64>()?.iter().all(|&x| x == 22.0));
        assert!(lu.as_slice::<f64>()?.iter().all(|&x| x == 23.0));
        assert_eq!(lpar.as_slice::<f64>()?, &[24.0]);
        Ok::<(), tenferro_tensor::Error>(())
    })?;
    lane_res.into_iter().next().ok_or("missing lane result")??;
    Ok(())
}
