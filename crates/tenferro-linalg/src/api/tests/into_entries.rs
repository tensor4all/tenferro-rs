//! The `_into` (overwrite) entries of cholesky, eigh, eigvalsh, svd, svdvals, triangular_solve
//! and qr (#2770): each writes what its allocating entry returns, never reads the destination,
//! and refuses a foreign destination mode before any destination is touched.

use num_complex::{Complex32, Complex64};
use tenferro_cpu::CpuEngine;
use tenferro_tensor::{
    AllocationDomainId, AllocationId, AxisVec, BackendStorage, BackendStorageHandle, DType, Dest,
    DotGeneralConfig, ErrorKind, MemoryKind, Placement, StorageBuffer, StridedSliceSpec, Tensor,
    TensorDot, TensorRead, TensorStructural, TensorView, TensorViewMut, TensorWrite, TypedTensor,
    TypedTensorViewMut,
};

use super::support::*;
use crate::{
    CholeskyOptions, Eig, Eigh, EighGauge, EighOptions, EigvalshOptions, FullPivLu,
    FullPivLuTruncated, FullPivLuTruncation, KeepDims, LinalgOps, Lu, NormOptions, NormOrd, Qr,
    QrGauge, QrOptions, RankRevealingQrOptions, RankRevealingQrResult, Slogdet, Svd, SvdOptions,
    SvdShape, SvdvalsOptions, TriangularSolveOptions, Uplo,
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

/// Assert `||A v_j - lambda_j v_j||_2 <= tol` and unit 2-norm columns for an `n x n` matrix.
fn assert_eigenpairs_c64(
    a: &[Complex64],
    n: usize,
    values: &[Complex64],
    vectors: &[Complex64],
    tol: f64,
) {
    assert_eq!(values.len(), n);
    assert_eq!(vectors.len(), n * n);
    for col in 0..n {
        let v = &vectors[col * n..(col + 1) * n];
        let v_norm = v.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
        assert!(
            (v_norm - 1.0).abs() <= tol,
            "eigenvector column {col} norm {v_norm} is not unit"
        );
        let lambda = values[col];
        let mut res_sq = 0.0_f64;
        for row in 0..n {
            let mut av = Complex64::new(0.0, 0.0);
            for k in 0..n {
                av += a[row + k * n] * v[k];
            }
            res_sq += (av - lambda * v[row]).norm_sqr();
        }
        let residual = res_sq.sqrt();
        assert!(
            residual <= tol,
            "eigenpair {col} residual {residual} exceeds {tol} (lambda={lambda:?})"
        );
    }
}

/// Assert two unordered eigenvalue multisets match within `tol`.
fn assert_eigenvalues_unordered_close(got: &[Complex64], want: &[Complex64], tol: f64) {
    assert_eq!(got.len(), want.len());
    let mut used = vec![false; want.len()];
    for &g in got {
        let pos = want
            .iter()
            .enumerate()
            .position(|(i, &w)| !used[i] && (g - w).norm() <= tol);
        assert!(
            pos.is_some(),
            "eigenvalue {g:?} not found in expected set {want:?}"
        );
        used[pos.unwrap()] = true;
    }
}

#[test]
fn eig_and_eigvals_into_handle_real_matrix_with_complex_conjugate_eigenvalues() -> TestResult<()> {
    let mut e = CpuEngine::serial();
    // [[1, -2], [2, 1]] in column-major order has eigenvalues 1 ± 2i.
    let entries_f64 = vec![1.0_f64, 2.0, -2.0, 1.0];
    let entries_c64: Vec<Complex64> = entries_f64
        .iter()
        .map(|&x| Complex64::new(x, 0.0))
        .collect();
    let expected_vals = [Complex64::new(1.0, 2.0), Complex64::new(1.0, -2.0)];
    let c64_nan = Complex64::new(f64::NAN, f64::NAN);

    // Typed f64 -> TypedTensor<Complex64> destinations.
    let typed_a = TypedTensor::<f64>::from_vec_col_major(vec![2, 2], entries_f64.clone())?;
    let mut t_vals = TypedTensor::<Complex64>::from_vec_col_major(vec![2], vec![c64_nan; 2])?;
    let mut t_vecs = TypedTensor::<Complex64>::from_vec_col_major(vec![2, 2], vec![c64_nan; 4])?;
    typed_a.eig_into(
        &mut e,
        Eig {
            values: Dest::overwrite(&mut t_vals),
            vectors: Dest::overwrite(&mut t_vecs),
        },
    )?;
    assert_eigenvalues_unordered_close(t_vals.host_data()?, &expected_vals, 1e-12);
    assert_eigenpairs_c64(
        &entries_c64,
        2,
        t_vals.host_data()?,
        t_vecs.host_data()?,
        1e-12,
    );

    let mut t_only_vals = TypedTensor::<Complex64>::from_vec_col_major(vec![2], vec![c64_nan; 2])?;
    typed_a.eigvals_into(&mut e, Dest::overwrite(&mut t_only_vals))?;
    assert_eigenvalues_unordered_close(t_only_vals.host_data()?, &expected_vals, 1e-12);

    // Erased f64 -> Tensor (DType::C64) destinations.
    let erased_a = Tensor::from_vec_col_major(vec![2, 2], entries_f64)?;
    let mut e_vals = Tensor::from_vec_col_major(vec![2], vec![c64_nan; 2])?;
    let mut e_vecs = Tensor::from_vec_col_major(vec![2, 2], vec![c64_nan; 4])?;
    erased_a.eig_into(
        &mut e,
        Eig {
            values: Dest::overwrite(&mut e_vals),
            vectors: Dest::overwrite(&mut e_vecs),
        },
    )?;
    assert_eq!(e_vals.dtype(), DType::C64);
    assert_eq!(e_vecs.dtype(), DType::C64);
    assert_eigenvalues_unordered_close(e_vals.as_slice::<Complex64>()?, &expected_vals, 1e-12);
    assert_eigenpairs_c64(
        &entries_c64,
        2,
        e_vals.as_slice::<Complex64>()?,
        e_vecs.as_slice::<Complex64>()?,
        1e-12,
    );

    let mut e_only_vals = Tensor::from_vec_col_major(vec![2], vec![c64_nan; 2])?;
    erased_a.eigvals_into(&mut e, Dest::overwrite(&mut e_only_vals))?;
    assert_eq!(e_only_vals.dtype(), DType::C64);
    assert_eigenvalues_unordered_close(e_only_vals.as_slice::<Complex64>()?, &expected_vals, 1e-12);

    // Typed f32 -> TypedTensor<Complex32> destinations.
    let c32_nan = Complex32::new(f32::NAN, f32::NAN);
    let typed_f32 = TypedTensor::<f32>::from_vec_col_major(vec![2, 2], vec![1.0, 2.0, -2.0, 1.0])?;
    let mut vals_32 = TypedTensor::<Complex32>::from_vec_col_major(vec![2], vec![c32_nan; 2])?;
    let mut vecs_32 = TypedTensor::<Complex32>::from_vec_col_major(vec![2, 2], vec![c32_nan; 4])?;
    typed_f32.eig_into(
        &mut e,
        Eig {
            values: Dest::overwrite(&mut vals_32),
            vectors: Dest::overwrite(&mut vecs_32),
        },
    )?;
    let vals_32_as_64: Vec<Complex64> = vals_32
        .host_data()?
        .iter()
        .map(|z| Complex64::new(f64::from(z.re), f64::from(z.im)))
        .collect();
    let vecs_32_as_64: Vec<Complex64> = vecs_32
        .host_data()?
        .iter()
        .map(|z| Complex64::new(f64::from(z.re), f64::from(z.im)))
        .collect();
    assert_eigenvalues_unordered_close(&vals_32_as_64, &expected_vals, 1e-5);
    assert_eigenpairs_c64(&entries_c64, 2, &vals_32_as_64, &vecs_32_as_64, 1e-5);

    let mut only_vals_32 = TypedTensor::<Complex32>::from_vec_col_major(vec![2], vec![c32_nan; 2])?;
    typed_f32.eigvals_into(&mut e, Dest::overwrite(&mut only_vals_32))?;
    let only_32_as_64: Vec<Complex64> = only_vals_32
        .host_data()?
        .iter()
        .map(|z| Complex64::new(f64::from(z.re), f64::from(z.im)))
        .collect();
    assert_eigenvalues_unordered_close(&only_32_as_64, &expected_vals, 1e-5);
    Ok(())
}

#[test]
fn eig_and_eigvals_into_handle_complex_batched_strided_and_empty_inputs() -> TestResult<()> {
    let mut e = CpuEngine::serial();
    let c64_nan = Complex64::new(f64::NAN, f64::NAN);

    // Non-Hermitian complex 2x2 matrix [[1+i, 2-i], [1, 3-2i]] (column-major).
    let mat = vec![
        Complex64::new(1.0, 1.0),
        Complex64::new(1.0, 0.0),
        Complex64::new(2.0, -1.0),
        Complex64::new(3.0, -2.0),
    ];
    let a = TypedTensor::<Complex64>::from_vec_col_major(vec![2, 2], mat.clone())?;
    let want = a.eig(&mut e)?;
    let mut vals = TypedTensor::<Complex64>::from_vec_col_major(vec![2], vec![c64_nan; 2])?;
    let mut vecs = TypedTensor::<Complex64>::from_vec_col_major(vec![2, 2], vec![c64_nan; 4])?;
    a.eig_into(
        &mut e,
        Eig {
            values: Dest::overwrite(&mut vals),
            vectors: Dest::overwrite(&mut vecs),
        },
    )?;
    assert_eigenpairs_c64(&mat, 2, vals.host_data()?, vecs.host_data()?, 1e-12);
    assert_eigenvalues_unordered_close(vals.host_data()?, want.values.host_data()?, 1e-12);

    let mut only_vals = TypedTensor::<Complex64>::from_vec_col_major(vec![2], vec![c64_nan; 2])?;
    a.eigvals_into(&mut e, Dest::overwrite(&mut only_vals))?;
    assert_eigenvalues_unordered_close(only_vals.host_data()?, want.values.host_data()?, 1e-12);

    // Batched [2, 2, 2] complex input (direct compact destination route).
    let mat2 = vec![
        Complex64::new(2.0, 0.5),
        Complex64::new(0.0, 1.0),
        Complex64::new(-1.0, 0.0),
        Complex64::new(-1.0, 2.0),
    ];
    let mut batched_data = mat.clone();
    batched_data.extend_from_slice(&mat2);
    let batched = Tensor::from_vec_col_major(vec![2, 2, 2], batched_data)?;
    let mut b_vals = Tensor::from_vec_col_major(vec![2, 2], vec![c64_nan; 4])?;
    let mut b_vecs = Tensor::from_vec_col_major(vec![2, 2, 2], vec![c64_nan; 8])?;
    batched.eig_into(
        &mut e,
        Eig {
            values: Dest::overwrite(&mut b_vals),
            vectors: Dest::overwrite(&mut b_vecs),
        },
    )?;
    assert_eq!(b_vals.dtype(), DType::C64);
    assert_eq!(b_vecs.dtype(), DType::C64);
    assert_eigenpairs_c64(
        &mat,
        2,
        &b_vals.as_slice::<Complex64>()?[0..2],
        &b_vecs.as_slice::<Complex64>()?[0..4],
        1e-12,
    );
    assert_eigenpairs_c64(
        &mat2,
        2,
        &b_vals.as_slice::<Complex64>()?[2..4],
        &b_vecs.as_slice::<Complex64>()?[4..8],
        1e-12,
    );

    // Negative-stride input + strided mutable destination (fallback compute-and-copy route).
    let rev = a
        .as_view()
        .slice_view(&[StridedSliceSpec::reverse(), StridedSliceSpec::reverse()])?;
    let rev_want = rev.eig(&mut e)?;
    let mut val_buf = vec![c64_nan; 4];
    let mut vec_buf = vec![c64_nan; 4];
    {
        let val_view = TypedTensorViewMut::from_slice(vec![2], vec![2], 0, &mut val_buf)?;
        let vec_view = TypedTensorViewMut::from_slice(vec![2, 2], vec![2, 1], 0, &mut vec_buf)?;
        rev.eig_into(
            &mut e,
            Eig {
                values: Dest::overwrite(val_view),
                vectors: Dest::overwrite(vec_view),
            },
        )?;
    }
    assert_eq!(val_buf[0], rev_want.values.host_data()?[0]);
    assert_eq!(val_buf[2], rev_want.values.host_data()?[1]);
    assert!(val_buf[1].re.is_nan() && val_buf[3].re.is_nan());
    // Transposed strides [2, 1]: logical (row, col) lives at row*2 + col.
    for col in 0..2 {
        for row in 0..2 {
            assert_eq!(
                vec_buf[row * 2 + col],
                rev_want.vectors.host_data()?[row + col * 2]
            );
        }
    }

    // Empty 0x0 and zero-batch [2, 2, 0] inputs take the fallback route cleanly.
    let empty = Tensor::from_vec_col_major(vec![0, 0], Vec::<f64>::new())?;
    let mut empty_vals = Tensor::from_vec_col_major(vec![0], Vec::<Complex64>::new())?;
    let mut empty_vecs = Tensor::from_vec_col_major(vec![0, 0], Vec::<Complex64>::new())?;
    empty.eig_into(
        &mut e,
        Eig {
            values: Dest::overwrite(&mut empty_vals),
            vectors: Dest::overwrite(&mut empty_vecs),
        },
    )?;
    empty.eigvals_into(&mut e, Dest::overwrite(&mut empty_vals))?;

    let zero_batch = Tensor::from_vec_col_major(vec![2, 2, 0], Vec::<Complex64>::new())?;
    let mut zb_vals = Tensor::from_vec_col_major(vec![2, 0], Vec::<Complex64>::new())?;
    let mut zb_vecs = Tensor::from_vec_col_major(vec![2, 2, 0], Vec::<Complex64>::new())?;
    zero_batch.eig_into(
        &mut e,
        Eig {
            values: Dest::overwrite(&mut zb_vals),
            vectors: Dest::overwrite(&mut zb_vecs),
        },
    )?;
    zero_batch.eigvals_into(&mut e, Dest::overwrite(&mut zb_vals))?;
    Ok(())
}

#[test]
fn det_and_slogdet_into_handle_regular_singular_complex_batched_and_empty_cases() -> TestResult<()>
{
    let mut e = CpuEngine::serial();

    // Singular real matrix [[1, 2], [2, 4]]: det == 0, sign == 0, log_abs_det == -inf.
    let singular_real =
        TypedTensor::<f64>::from_vec_col_major(vec![2, 2], vec![1.0, 2.0, 2.0, 4.0])?;
    let mut det_out = TypedTensor::<f64>::from_vec_col_major(vec![], vec![f64::NAN])?;
    singular_real.det_into(&mut e, Dest::overwrite(&mut det_out))?;
    assert_eq!(det_out.host_data()?, &[0.0]);

    let mut sign_out = TypedTensor::<f64>::from_vec_col_major(vec![], vec![f64::NAN])?;
    let mut log_out = TypedTensor::<f64>::from_vec_col_major(vec![], vec![f64::NAN])?;
    singular_real.slogdet_into(
        &mut e,
        Slogdet {
            sign: Dest::overwrite(&mut sign_out),
            log_abs_det: Dest::overwrite(&mut log_out),
        },
    )?;
    assert_eq!(sign_out.host_data()?, &[0.0]);
    assert_eq!(log_out.host_data()?, &[f64::NEG_INFINITY]);

    // Singular complex matrix [[1+i, 0], [0, 0]]: det == 0, sign == 0 (C64), log_abs_det == -inf (F64).
    let c64_nan = Complex64::new(f64::NAN, f64::NAN);
    let singular_c64 = Tensor::from_vec_col_major(
        vec![2, 2],
        vec![
            Complex64::new(1.0, 1.0),
            Complex64::new(0.0, 0.0),
            Complex64::new(0.0, 0.0),
            Complex64::new(0.0, 0.0),
        ],
    )?;
    let mut c_det = Tensor::from_vec_col_major(vec![], vec![c64_nan])?;
    singular_c64.det_into(&mut e, Dest::overwrite(&mut c_det))?;
    assert_eq!(c_det.dtype(), DType::C64);
    assert_eq!(c_det.as_slice::<Complex64>()?, &[Complex64::new(0.0, 0.0)]);

    let mut c_sign = Tensor::from_vec_col_major(vec![], vec![c64_nan])?;
    let mut c_log = Tensor::from_vec_col_major(vec![], vec![f64::NAN])?;
    singular_c64.slogdet_into(
        &mut e,
        Slogdet {
            sign: Dest::overwrite(&mut c_sign),
            log_abs_det: Dest::overwrite(&mut c_log),
        },
    )?;
    assert_eq!(c_sign.dtype(), DType::C64);
    assert_eq!(c_log.dtype(), DType::F64);
    assert_eq!(c_sign.as_slice::<Complex64>()?, &[Complex64::new(0.0, 0.0)]);
    assert_eq!(c_log.as_slice::<f64>()?, &[f64::NEG_INFINITY]);

    // Complex non-singular batched [2, 2, 2]: diag(i, 2) (det = 2i) and diag(-3, 1+i) (det = -3-3i).
    let batched_c64 = TypedTensor::<Complex64>::from_vec_col_major(
        vec![2, 2, 2],
        vec![
            Complex64::new(0.0, 1.0),
            Complex64::new(0.0, 0.0),
            Complex64::new(0.0, 0.0),
            Complex64::new(2.0, 0.0),
            Complex64::new(-3.0, 0.0),
            Complex64::new(0.0, 0.0),
            Complex64::new(0.0, 0.0),
            Complex64::new(1.0, 1.0),
        ],
    )?;
    let want_det = batched_c64.det(&mut e)?;
    let want_slog = batched_c64.slogdet(&mut e)?;
    let mut b_det = TypedTensor::<Complex64>::from_vec_col_major(vec![2], vec![c64_nan; 2])?;
    let mut b_sign = TypedTensor::<Complex64>::from_vec_col_major(vec![2], vec![c64_nan; 2])?;
    let mut b_log = TypedTensor::<f64>::from_vec_col_major(vec![2], vec![f64::NAN; 2])?;
    batched_c64.det_into(&mut e, Dest::overwrite(&mut b_det))?;
    batched_c64.slogdet_into(
        &mut e,
        Slogdet {
            sign: Dest::overwrite(&mut b_sign),
            log_abs_det: Dest::overwrite(&mut b_log),
        },
    )?;
    assert_eq!(bits(&b_det)?, bits(&want_det)?);
    assert_eq!(bits(&b_sign)?, bits(&want_slog.sign)?);
    assert_eq!(b_log.host_data()?, want_slog.log_abs_det.host_data()?);

    // Empty 0x0 square matrix: det = 1, sign = 1, log_abs_det = 0.
    let empty = Tensor::from_vec_col_major(vec![0, 0], Vec::<f32>::new())?;
    let mut e_det = Tensor::from_vec_col_major(vec![], vec![f32::NAN])?;
    let mut e_sign = Tensor::from_vec_col_major(vec![], vec![f32::NAN])?;
    let mut e_log = Tensor::from_vec_col_major(vec![], vec![f32::NAN])?;
    empty.det_into(&mut e, Dest::overwrite(&mut e_det))?;
    empty.slogdet_into(
        &mut e,
        Slogdet {
            sign: Dest::overwrite(&mut e_sign),
            log_abs_det: Dest::overwrite(&mut e_log),
        },
    )?;
    assert_eq!(e_det.dtype(), DType::F32);
    assert_eq!(e_det.as_slice::<f32>()?, &[1.0]);
    assert_eq!(e_sign.as_slice::<f32>()?, &[1.0]);
    assert_eq!(e_log.as_slice::<f32>()?, &[0.0]);
    Ok(())
}

#[test]
fn norm_into_handles_real_and_complex_inputs_with_axis_order_and_keep_dims() -> TestResult<()> {
    let mut e = CpuEngine::serial();

    // Real 2x3 matrix [[3, 0, -1], [4, 2, 0]] (col-major).
    let real =
        TypedTensor::<f64>::from_vec_col_major(vec![2, 3], vec![3.0, 4.0, 0.0, 2.0, -1.0, 0.0])?;
    // Full Frobenius scalar.
    let mut scalar = TypedTensor::<f64>::from_vec_col_major(vec![], vec![f64::NAN])?;
    real.norm_into(
        &NormOptions::default(),
        &mut e,
        Dest::overwrite(&mut scalar),
    )?;
    assert!((scalar.host_data()?[0] - 30.0_f64.sqrt()).abs() < 1e-12);

    // Axis 0 (columns), keep_dims = No and Yes.
    let axis0 = NormOptions::default()
        .ord(NormOrd::P(2.0))
        .axes(Some([0].into_iter().collect::<AxisVec>()));
    let mut col_norms = TypedTensor::<f64>::from_vec_col_major(vec![3], vec![f64::NAN; 3])?;
    real.norm_into(&axis0, &mut e, Dest::overwrite(&mut col_norms))?;
    assert_eq!(col_norms.host_data()?, &[5.0, 2.0, 1.0]);

    let axis0_kd = axis0.clone().keep_dims(KeepDims::Yes);
    let mut col_norms_kd = TypedTensor::<f64>::from_vec_col_major(vec![1, 3], vec![f64::NAN; 3])?;
    real.norm_into(&axis0_kd, &mut e, Dest::overwrite(&mut col_norms_kd))?;
    assert_eq!(col_norms_kd.host_data()?, &[5.0, 2.0, 1.0]);

    // Negative axis -1 (rows) with L1, Inf, Zero.
    for (ord, expected) in [
        (NormOrd::P(1.0), [4.0, 6.0]),
        (NormOrd::Inf, [3.0, 4.0]),
        (NormOrd::Zero, [2.0, 2.0]),
    ] {
        let opts = NormOptions::default()
            .ord(ord)
            .axes(Some([-1].into_iter().collect::<AxisVec>()));
        let mut out = TypedTensor::<f64>::from_vec_col_major(vec![2], vec![f64::NAN; 2])?;
        real.norm_into(&opts, &mut e, Dest::overwrite(&mut out))?;
        assert_eq!(out.host_data()?, &expected, "{ord:?}");
    }

    // Complex 2x2x2 batched matrix norm over axes [0, 1] and empty axes [].
    let complex = TypedTensor::<Complex64>::from_vec_col_major(
        vec![2, 2, 2],
        vec![
            Complex64::new(3.0, 4.0),
            Complex64::new(0.0, 0.0),
            Complex64::new(0.0, 0.0),
            Complex64::new(0.0, 2.0),
            Complex64::new(0.0, 0.0),
            Complex64::new(6.0, 8.0),
            Complex64::new(0.0, -3.0),
            Complex64::new(0.0, 0.0),
        ],
    )?;
    let spectral = NormOptions::default()
        .ord(NormOrd::P(2.0))
        .axes(Some([0, 1].into_iter().collect::<AxisVec>()));
    let mut spec_out = TypedTensor::<f64>::from_vec_col_major(vec![2], vec![f64::NAN; 2])?;
    complex.norm_into(&spectral, &mut e, Dest::overwrite(&mut spec_out))?;
    assert!((spec_out.host_data()?[0] - 5.0).abs() < 1e-12);
    assert!((spec_out.host_data()?[1] - 10.0).abs() < 1e-12);

    // Complex32 erased -> F32 real magnitude destination with empty axes [] (elementwise abs).
    let complex32 = Tensor::from_vec_col_major(
        vec![2],
        vec![Complex32::new(3.0, 4.0), Complex32::new(0.0, -5.0)],
    )?;
    let empty_axes = NormOptions::default().axes(Some(AxisVec::new()));
    let mut abs_out = Tensor::from_vec_col_major(vec![2], vec![f32::NAN; 2])?;
    complex32.norm_into(&empty_axes, &mut e, Dest::overwrite(&mut abs_out))?;
    assert_eq!(abs_out.dtype(), DType::F32);
    assert_eq!(abs_out.as_slice::<f32>()?, &[5.0, 5.0]);
    Ok(())
}

/// `norm_into` closes by copying its result, not by the dot contraction path, so a destination
/// view above the dot copy ABI's rank limit is a valid copy-closing destination.
#[test]
fn norm_into_accepts_a_destination_view_above_the_dot_copy_rank_limit() -> TestResult<()> {
    let mut e = CpuEngine::serial();
    let rank = 26;
    let mut shape = vec![1usize; rank];
    shape[0] = 2;
    let input = Tensor::from_vec_col_major(shape.clone(), vec![3.0_f64, -4.0])?;
    let mut root = vec![7.5_f64; 8];
    let strides = vec![2isize; rank];
    {
        let view = TypedTensorViewMut::from_slice(shape, strides, 1, &mut root)?;
        input.norm_into(
            &NormOptions::default().axes(Some(AxisVec::new())),
            &mut e,
            Dest::overwrite(TensorWrite::from_view(TensorViewMut::F64(view))),
        )?;
    }
    assert_eq!(root[1], 3.0);
    assert_eq!(root[3], 4.0);
    for (index, &value) in root.iter().enumerate() {
        if index != 1 && index != 3 {
            assert_eq!(value, 7.5, "guard at {index} changed");
        }
    }
    Ok(())
}

#[test]
fn eig_eigvals_det_slogdet_norm_into_preserve_sentinels_on_invalid_final_field_and_modes(
) -> TestResult<()> {
    let mut e = CpuEngine::serial();
    let a = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, -2.0, 1.0])?;
    let ac = Tensor::from_vec_col_major(
        vec![2, 2],
        vec![
            Complex64::new(2.0, 1.0),
            Complex64::new(0.0, 0.0),
            Complex64::new(0.0, 0.0),
            Complex64::new(3.0, -1.0),
        ],
    )?;
    let c_sent = Complex64::new(7.5, -2.25);

    // eig_into: valid `values`, invalid FINAL field `vectors` (shape, dtype, mode).
    {
        let mut vals = Tensor::from_vec_col_major(vec![2], vec![c_sent; 2])?;
        let mut bad_shape = Tensor::from_vec_col_major(vec![2, 3], vec![c_sent; 6])?;
        let err = a
            .eig_into(
                &mut e,
                Eig {
                    values: Dest::overwrite(&mut vals),
                    vectors: Dest::overwrite(&mut bad_shape),
                },
            )
            .expect_err("eig wrong vectors shape");
        assert!(matches!(err.kind(), ErrorKind::Validation(_)), "{err}");
        assert_eq!(vals.as_slice::<Complex64>()?, &[c_sent; 2]);
        assert_eq!(bad_shape.as_slice::<Complex64>()?, &[c_sent; 6]);

        let mut bad_dtype = Tensor::from_vec_col_major(vec![2, 2], vec![9.5_f64; 4])?;
        let err = a
            .eig_into(
                &mut e,
                Eig {
                    values: Dest::overwrite(&mut vals),
                    vectors: Dest::overwrite(&mut bad_dtype),
                },
            )
            .expect_err("eig wrong vectors dtype");
        assert!(matches!(err.kind(), ErrorKind::Validation(_)), "{err}");
        assert_eq!(vals.as_slice::<Complex64>()?, &[c_sent; 2]);
        assert_eq!(bad_dtype.as_slice::<f64>()?, &[9.5_f64; 4]);

        let mut vecs = Tensor::from_vec_col_major(vec![2, 2], vec![c_sent; 4])?;
        let err = a
            .eig_into(
                &mut e,
                Eig {
                    values: Dest::overwrite(&mut vals),
                    vectors: Dest::accumulate(&mut vecs),
                },
            )
            .expect_err("eig accumulate on final field");
        assert_eq!(err.kind(), ErrorKind::Unsupported, "{err}");
        assert_eq!(vals.as_slice::<Complex64>()?, &[c_sent; 2]);
        assert_eq!(vecs.as_slice::<Complex64>()?, &[c_sent; 4]);
    }

    // slogdet_into: valid `sign`, invalid FINAL field `log_abs_det` (shape, dtype, mode).
    {
        let mut sign = Tensor::from_vec_col_major(vec![], vec![c_sent])?;
        let mut bad_shape = Tensor::from_vec_col_major(vec![1], vec![9.5_f64])?;
        let err = ac
            .slogdet_into(
                &mut e,
                Slogdet {
                    sign: Dest::overwrite(&mut sign),
                    log_abs_det: Dest::overwrite(&mut bad_shape),
                },
            )
            .expect_err("slogdet wrong log_abs_det shape");
        assert!(matches!(err.kind(), ErrorKind::Validation(_)), "{err}");
        assert_eq!(sign.as_slice::<Complex64>()?, &[c_sent]);
        assert_eq!(bad_shape.as_slice::<f64>()?, &[9.5_f64]);

        // Complex input requires real `log_abs_det`, not Complex64.
        let mut bad_dtype = Tensor::from_vec_col_major(vec![], vec![c_sent])?;
        let err = ac
            .slogdet_into(
                &mut e,
                Slogdet {
                    sign: Dest::overwrite(&mut sign),
                    log_abs_det: Dest::overwrite(&mut bad_dtype),
                },
            )
            .expect_err("slogdet complex log_abs_det dtype");
        assert!(matches!(err.kind(), ErrorKind::Validation(_)), "{err}");
        assert_eq!(sign.as_slice::<Complex64>()?, &[c_sent]);
        assert_eq!(bad_dtype.as_slice::<Complex64>()?, &[c_sent]);

        let mut log_ok = Tensor::from_vec_col_major(vec![], vec![9.5_f64])?;
        let err = ac
            .slogdet_into(
                &mut e,
                Slogdet {
                    sign: Dest::overwrite(&mut sign),
                    log_abs_det: Dest::scaled(&mut log_ok, 2.0, 0.0),
                },
            )
            .expect_err("slogdet scaled on final field");
        assert_eq!(err.kind(), ErrorKind::Unsupported, "{err}");
        assert_eq!(sign.as_slice::<Complex64>()?, &[c_sent]);
        assert_eq!(log_ok.as_slice::<f64>()?, &[9.5_f64]);
    }

    // eigvals_into, det_into, norm_into: wrong dtype, wrong shape, and unsupported modes.
    {
        let mut wrong_eigvals = Tensor::from_vec_col_major(vec![2], vec![9.5_f64; 2])?;
        let err = a
            .eigvals_into(&mut e, Dest::overwrite(&mut wrong_eigvals))
            .expect_err("eigvals real destination");
        assert!(matches!(err.kind(), ErrorKind::Validation(_)), "{err}");
        assert_eq!(wrong_eigvals.as_slice::<f64>()?, &[9.5_f64; 2]);

        let mut eigvals_ok = Tensor::from_vec_col_major(vec![2], vec![c_sent; 2])?;
        let err = a
            .eigvals_into(&mut e, Dest::accumulate(&mut eigvals_ok))
            .expect_err("eigvals accumulate");
        assert_eq!(err.kind(), ErrorKind::Unsupported, "{err}");
        assert_eq!(eigvals_ok.as_slice::<Complex64>()?, &[c_sent; 2]);

        let mut wrong_det = Tensor::from_vec_col_major(vec![1], vec![9.5_f64])?;
        let err = a
            .det_into(&mut e, Dest::overwrite(&mut wrong_det))
            .expect_err("det non-scalar destination");
        assert!(matches!(err.kind(), ErrorKind::Validation(_)), "{err}");
        assert_eq!(wrong_det.as_slice::<f64>()?, &[9.5_f64]);

        let mut det_ok = Tensor::from_vec_col_major(vec![], vec![9.5_f64])?;
        let err = a
            .det_into(&mut e, Dest::scaled(&mut det_ok, 1.0, 1.0))
            .expect_err("det scaled");
        assert_eq!(err.kind(), ErrorKind::Unsupported, "{err}");
        assert_eq!(det_ok.as_slice::<f64>()?, &[9.5_f64]);

        // Complex input requires real magnitude destination for `norm_into`.
        let mut wrong_norm = Tensor::from_vec_col_major(vec![], vec![c_sent])?;
        let err = ac
            .norm_into(
                &NormOptions::default(),
                &mut e,
                Dest::overwrite(&mut wrong_norm),
            )
            .expect_err("norm complex destination");
        assert!(matches!(err.kind(), ErrorKind::Validation(_)), "{err}");
        assert_eq!(wrong_norm.as_slice::<Complex64>()?, &[c_sent]);

        let mut norm_ok = Tensor::from_vec_col_major(vec![], vec![9.5_f64])?;
        let err = ac
            .norm_into(
                &NormOptions::default(),
                &mut e,
                Dest::accumulate(&mut norm_ok),
            )
            .expect_err("norm accumulate");
        assert_eq!(err.kind(), ErrorKind::Unsupported, "{err}");
        assert_eq!(norm_ok.as_slice::<f64>()?, &[9.5_f64]);

        // Invalid input (non-square, unsupported dtype) and invalid norm options preserve sentinels.
        let rect = Tensor::from_vec_col_major(vec![2, 3], vec![1.0_f64; 6])?;
        let mut rect_det = Tensor::from_vec_col_major(vec![], vec![9.5_f64])?;
        let err = rect
            .det_into(&mut e, Dest::overwrite(&mut rect_det))
            .expect_err("det rectangular input");
        assert!(matches!(err.kind(), ErrorKind::Validation(_)), "{err}");
        assert_eq!(rect_det.as_slice::<f64>()?, &[9.5_f64]);

        let int_mat = Tensor::from_vec_col_major(vec![2, 2], vec![1_i64, 0, 0, 1])?;
        let mut int_vals = Tensor::from_vec_col_major(vec![2], vec![c_sent; 2])?;
        let err = int_mat
            .eigvals_into(&mut e, Dest::overwrite(&mut int_vals))
            .expect_err("eigvals integer input");
        assert_eq!(err.kind(), ErrorKind::Unsupported, "{err}");
        assert_eq!(int_vals.as_slice::<Complex64>()?, &[c_sent; 2]);

        let bad_norm_opts = NormOptions::default().ord(NormOrd::P(0.0));
        let mut bad_norm_out = Tensor::from_vec_col_major(vec![], vec![9.5_f64])?;
        let err = a
            .norm_into(&bad_norm_opts, &mut e, Dest::overwrite(&mut bad_norm_out))
            .expect_err("norm P(0.0)");
        assert!(matches!(err.kind(), ErrorKind::Validation(_)), "{err}");
        assert_eq!(bad_norm_out.as_slice::<f64>()?, &[9.5_f64]);

        // Lane engine refuses `eigvals_into` without writing sentinels.
        let mut pools = [tenferro_cpu::BufferPool::new()];
        let lane_res = e.with_lanes(&[1], &mut pools, |_, lane| {
            let mut lane_vals =
                Tensor::from_vec_col_major(vec![2], vec![c_sent; 2]).expect("sentinel");
            let err = a
                .eigvals_into(lane, Dest::overwrite(&mut lane_vals))
                .expect_err("lane eigvals_into");
            assert_eq!(err.kind(), ErrorKind::Unsupported, "{err}");
            assert_eq!(lane_vals.as_slice::<Complex64>().unwrap(), &[c_sent; 2]);
        })?;
        assert_eq!(lane_res.len(), 1);
    }
    Ok(())
}

/// Backend storage whose identity is supplied by the test, so two separate tensors can model
/// overlapping allocations without forming overlapping Rust references.
#[derive(Debug)]
struct SharedStorage {
    domain: AllocationDomainId,
    allocation: AllocationId,
    len: usize,
}

impl<T: Send + Sync + 'static> BackendStorage<T> for SharedStorage {
    fn backend_family(&self) -> &'static str {
        "test-shared"
    }

    fn len(&self) -> usize {
        self.len
    }

    fn allocation_domain(&self) -> Option<AllocationDomainId> {
        Some(self.domain)
    }

    fn allocation_id(&self) -> Option<AllocationId> {
        Some(self.allocation)
    }

    fn as_any(&self) -> &(dyn std::any::Any + 'static) {
        self
    }
}

fn shared_tensor<T: tenferro_tensor::TensorScalar + Send + Sync + 'static>(
    shape: &[usize],
    domain: AllocationDomainId,
    allocation: AllocationId,
) -> Tensor {
    let len = shape.iter().product();
    let storage = SharedStorage {
        domain,
        allocation,
        len,
    };
    let typed = TypedTensor::<T>::from_buffer_col_major(
        shape.to_vec(),
        StorageBuffer::Backend(Box::new(storage)),
        Placement::default(),
    )
    .expect("shared tensor");
    Tensor::from_typed(typed)
}

#[test]
fn eig_and_eigvals_into_keep_destinations_on_a_late_failing_batch_item() -> TestResult<()> {
    let mut e = CpuEngine::serial();
    // A [2, 2, 2] batch: the first matrix is diagonalizable, the second is all NaN.
    let mut data = vec![1.0_f64, 0.0, 0.0, 2.0];
    data.extend(std::iter::repeat_n(f64::NAN, 4));
    let a = Tensor::from_vec_col_major(vec![2, 2, 2], data)?;
    let sentinel = Complex64::new(7.5, -2.25);
    let want_vals = vec![sentinel; 4];
    let want_vecs = vec![sentinel; 8];

    let mut vals = Tensor::from_vec_col_major(vec![2, 2], want_vals.clone())?;
    let mut vecs = Tensor::from_vec_col_major(vec![2, 2, 2], want_vecs.clone())?;
    let err = a
        .eig_into(
            &mut e,
            Eig {
                values: Dest::overwrite(&mut vals),
                vectors: Dest::overwrite(&mut vecs),
            },
        )
        .expect_err("late NaN batch item");
    assert!(matches!(err.kind(), ErrorKind::NumericalFailure), "{err}");
    assert_eq!(vals.as_slice::<Complex64>()?, &want_vals[..]);
    assert_eq!(vecs.as_slice::<Complex64>()?, &want_vecs[..]);

    let mut only_vals = Tensor::from_vec_col_major(vec![2, 2], want_vals.clone())?;
    let err = a
        .eigvals_into(&mut e, Dest::overwrite(&mut only_vals))
        .expect_err("late NaN batch item");
    assert!(matches!(err.kind(), ErrorKind::NumericalFailure), "{err}");
    assert_eq!(only_vals.as_slice::<Complex64>()?, &want_vals[..]);

    // A single failing matrix keeps its destinations too.
    let nan_only = Tensor::from_vec_col_major(vec![2, 2], vec![f64::NAN; 4])?;
    let mut single_vals = Tensor::from_vec_col_major(vec![2], vec![sentinel; 2])?;
    let mut single_vecs = Tensor::from_vec_col_major(vec![2, 2], vec![sentinel; 4])?;
    let err = nan_only
        .eig_into(
            &mut e,
            Eig {
                values: Dest::overwrite(&mut single_vals),
                vectors: Dest::overwrite(&mut single_vecs),
            },
        )
        .expect_err("NaN single matrix");
    assert!(matches!(err.kind(), ErrorKind::NumericalFailure), "{err}");
    assert_eq!(single_vals.as_slice::<Complex64>()?, &[sentinel; 2]);
    assert_eq!(single_vecs.as_slice::<Complex64>()?, &[sentinel; 4]);
    Ok(())
}

#[test]
fn eig_eigvals_det_slogdet_norm_into_refuse_overlapping_storage() -> TestResult<()> {
    let mut e = CpuEngine::serial();
    let input_id = AllocationId::from_backend_id(1);
    let output_id = AllocationId::from_backend_id(2);
    let input_domain = AllocationDomainId::fresh();
    let output_domain = AllocationDomainId::fresh();

    // eig_into: destination `values` overlaps the input.
    let input = shared_tensor::<f64>(&[2, 2], input_domain, input_id);
    let mut values = shared_tensor::<Complex64>(&[2], input_domain, input_id);
    let mut vectors = shared_tensor::<Complex64>(&[2, 2], output_domain, output_id);
    let err = input
        .eig_into(
            &mut e,
            Eig {
                values: Dest::overwrite(&mut values),
                vectors: Dest::overwrite(&mut vectors),
            },
        )
        .expect_err("eig input/output overlap");
    assert!(matches!(err.kind(), ErrorKind::Validation(_)), "{err}");
    assert!(err.to_string().contains("overlaps"), "{err}");

    // eig_into: `values` and `vectors` overlap each other.
    let input = shared_tensor::<f64>(&[2, 2], input_domain, input_id);
    let mut values = shared_tensor::<Complex64>(&[2], output_domain, output_id);
    let mut vectors = shared_tensor::<Complex64>(&[2, 2], output_domain, output_id);
    let err = input
        .eig_into(
            &mut e,
            Eig {
                values: Dest::overwrite(&mut values),
                vectors: Dest::overwrite(&mut vectors),
            },
        )
        .expect_err("eig values/vectors overlap");
    assert!(matches!(err.kind(), ErrorKind::Validation(_)), "{err}");
    assert!(err.to_string().contains("overlaps"), "{err}");

    // eigvals_into: destination overlaps the input.
    let input = shared_tensor::<f64>(&[2, 2], input_domain, input_id);
    let mut values = shared_tensor::<Complex64>(&[2], input_domain, input_id);
    let err = input
        .eigvals_into(&mut e, Dest::overwrite(&mut values))
        .expect_err("eigvals input/output overlap");
    assert!(matches!(err.kind(), ErrorKind::Validation(_)), "{err}");
    assert!(err.to_string().contains("overlaps"), "{err}");

    // det_into: destination overlaps the input.
    let input = shared_tensor::<f64>(&[2, 2], input_domain, input_id);
    let mut out = shared_tensor::<f64>(&[], input_domain, input_id);
    let err = input
        .det_into(&mut e, Dest::overwrite(&mut out))
        .expect_err("det input/output overlap");
    assert!(matches!(err.kind(), ErrorKind::Validation(_)), "{err}");
    assert!(err.to_string().contains("overlaps"), "{err}");

    // slogdet_into: `sign` and `log_abs_det` overlap each other.
    let input = shared_tensor::<f64>(&[2, 2], input_domain, input_id);
    let mut sign = shared_tensor::<f64>(&[], output_domain, output_id);
    let mut log_abs_det = shared_tensor::<f64>(&[], output_domain, output_id);
    let err = input
        .slogdet_into(
            &mut e,
            Slogdet {
                sign: Dest::overwrite(&mut sign),
                log_abs_det: Dest::overwrite(&mut log_abs_det),
            },
        )
        .expect_err("slogdet sign/log_abs_det overlap");
    assert!(matches!(err.kind(), ErrorKind::Validation(_)), "{err}");
    assert!(err.to_string().contains("overlaps"), "{err}");

    // norm_into: destination overlaps the input.
    let input = shared_tensor::<f64>(&[2, 2], input_domain, input_id);
    let mut out = shared_tensor::<f64>(&[], input_domain, input_id);
    let err = input
        .norm_into(&NormOptions::default(), &mut e, Dest::overwrite(&mut out))
        .expect_err("norm input/output overlap");
    assert!(matches!(err.kind(), ErrorKind::Validation(_)), "{err}");
    assert!(err.to_string().contains("overlaps"), "{err}");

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
