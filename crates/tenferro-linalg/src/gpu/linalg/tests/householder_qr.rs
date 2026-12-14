//! Host-side unit tests and CPU algebraic reference checks for compact-Householder
//! reflector truncation.
//!
//! The reference checks below verify the Forward/Columnwise Householder algebra on
//! the CPU (`f64` and `Complex64`), not the CUDA execution path.

use super::super::forward_q_reflector_count;
use faer::Mat;
use num_complex::Complex64;

fn f64_matrix(m: usize, n: usize, seed: usize) -> Mat<f64> {
    Mat::from_fn(m, n, |row, col| {
        let r = (row + seed) as f64;
        let c = (col + 3 * seed) as f64;
        let sign = if (row + col + seed).is_multiple_of(2) {
            1.0
        } else {
            -1.0
        };
        sign * (1.25 + 0.7 * r - 0.45 * c + 0.13 * r * c) + if row == col { -0.35 } else { 0.0 }
    })
}

fn c64_matrix(m: usize, n: usize, seed: usize) -> Mat<Complex64> {
    Mat::from_fn(m, n, |row, col| {
        let r = (row + seed) as f64;
        let c = (col + 3 * seed) as f64;
        let re = (0.71 * r - 0.53 * c + 0.2).cos() + if row == col { -1.1 } else { 0.0 };
        let im = (0.43 * r + 0.89 * c - 0.1).sin() + if row == col { 0.6 } else { 0.0 };
        Complex64::new(re, im)
    })
}

fn shifted_identity_f64(m: usize, start: usize, end: usize) -> Mat<f64> {
    Mat::from_fn(
        m,
        end - start,
        |row, col| {
            if row == start + col {
                1.0
            } else {
                0.0
            }
        },
    )
}

fn shifted_identity_c64(m: usize, start: usize, end: usize) -> Mat<Complex64> {
    Mat::from_fn(m, end - start, |row, col| {
        if row == start + col {
            Complex64::new(1.0, 0.0)
        } else {
            Complex64::new(0.0, 0.0)
        }
    })
}

/// LAPACK/cuSOLVER Forward/Columnwise `geqrf` reference for `f64`:
/// `A = H_0 H_1 ... H_{k-1} R` with `H_j = I - tau_j v_j v_j^T`.
fn cpu_geqrf_f64(a: &Mat<f64>) -> (Mat<f64>, Vec<f64>) {
    let m = a.nrows();
    let n = a.ncols();
    let k = m.min(n);
    let mut packed = a.clone();
    let mut tau = vec![0.0_f64; k];
    for j in 0..k {
        let tail_norm_sq: f64 = ((j + 1)..m).map(|i| packed[(i, j)].powi(2)).sum();
        if tail_norm_sq == 0.0 {
            tau[j] = 0.0;
            continue;
        }
        let alpha = packed[(j, j)];
        let norm = (alpha * alpha + tail_norm_sq).sqrt();
        let beta = if alpha >= 0.0 { -norm } else { norm };
        let denom = alpha - beta;
        tau[j] = (beta - alpha) / beta;
        packed[(j, j)] = beta;
        for i in (j + 1)..m {
            packed[(i, j)] /= denom;
        }
        for col in (j + 1)..n {
            let mut dot = packed[(j, col)];
            for i in (j + 1)..m {
                dot += packed[(i, j)] * packed[(i, col)];
            }
            let factor = tau[j] * dot;
            packed[(j, col)] -= factor;
            for i in (j + 1)..m {
                let v_ij = packed[(i, j)];
                packed[(i, col)] -= factor * v_ij;
            }
        }
    }
    (packed, tau)
}

/// LAPACK/cuSOLVER Forward/Columnwise `geqrf` reference for `Complex64`:
/// `A = H_0 H_1 ... H_{k-1} R` with `H_j = I - tau_j v_j v_j^H`.
fn cpu_geqrf_c64(a: &Mat<Complex64>) -> (Mat<Complex64>, Vec<Complex64>) {
    let m = a.nrows();
    let n = a.ncols();
    let k = m.min(n);
    let mut packed = a.clone();
    let mut tau = vec![Complex64::new(0.0, 0.0); k];
    for j in 0..k {
        let tail_norm_sq: f64 = ((j + 1)..m).map(|i| packed[(i, j)].norm_sqr()).sum();
        let alpha = packed[(j, j)];
        if tail_norm_sq == 0.0 && alpha.im == 0.0 {
            tau[j] = Complex64::new(0.0, 0.0);
            continue;
        }
        let norm = (alpha.norm_sqr() + tail_norm_sq).sqrt();
        let beta = if alpha.re >= 0.0 { -norm } else { norm };
        let beta_c = Complex64::new(beta, 0.0);
        let denom = alpha - beta_c;
        tau[j] = (beta_c - alpha) / beta;
        packed[(j, j)] = beta_c;
        for i in (j + 1)..m {
            packed[(i, j)] /= denom;
        }
        let tau_conj = tau[j].conj();
        for col in (j + 1)..n {
            let mut dot = packed[(j, col)];
            for i in (j + 1)..m {
                dot += packed[(i, j)].conj() * packed[(i, col)];
            }
            let factor = tau_conj * dot;
            packed[(j, col)] -= factor;
            for i in (j + 1)..m {
                let v_ij = packed[(i, j)];
                packed[(i, col)] -= factor * v_ij;
            }
        }
    }
    (packed, tau)
}

fn explicit_v_f64(packed: &Mat<f64>, reflectors: usize) -> Mat<f64> {
    Mat::from_fn(packed.nrows(), reflectors, |row, col| {
        if row < col {
            0.0
        } else if row == col {
            1.0
        } else {
            packed[(row, col)]
        }
    })
}

fn explicit_v_c64(packed: &Mat<Complex64>, reflectors: usize) -> Mat<Complex64> {
    Mat::from_fn(packed.nrows(), reflectors, |row, col| {
        if row < col {
            Complex64::new(0.0, 0.0)
        } else if row == col {
            Complex64::new(1.0, 0.0)
        } else {
            packed[(row, col)]
        }
    })
}

/// Forward/Columnwise `larft` triangular factor `T` (`r x r`) for `f64`.
fn cpu_larft_f64(v: &Mat<f64>, tau: &[f64]) -> Mat<f64> {
    let r = v.ncols();
    let mut t = Mat::<f64>::zeros(r, r);
    for j in 0..r {
        t[(j, j)] = tau[j];
        if j > 0 {
            let v_prev = v.as_ref().subcols(0, j);
            let v_j = v.as_ref().subcols(j, 1);
            let t_prev = t.as_ref().submatrix(0, 0, j, j);
            let w = v_prev.transpose() * v_j;
            let col = t_prev * w;
            for i in 0..j {
                t[(i, j)] = -tau[j] * col[(i, 0)];
            }
        }
    }
    t
}

/// Forward/Columnwise `larft` triangular factor `T` (`r x r`) for `Complex64`.
fn cpu_larft_c64(v: &Mat<Complex64>, tau: &[Complex64]) -> Mat<Complex64> {
    let r = v.ncols();
    let mut t = Mat::<Complex64>::zeros(r, r);
    for j in 0..r {
        t[(j, j)] = tau[j];
        if j > 0 {
            let v_prev = v.as_ref().subcols(0, j);
            let v_j = v.as_ref().subcols(j, 1);
            let t_prev = t.as_ref().submatrix(0, 0, j, j);
            let w = v_prev.adjoint() * v_j;
            let col = t_prev * w;
            for i in 0..j {
                t[(i, j)] = -tau[j] * col[(i, 0)];
            }
        }
    }
    t
}

/// Blocked application `(I - V_r op(T_r) V_r^T) * target` matching the 3-GEMM CUDA path.
fn apply_blocked_f64(
    packed: &Mat<f64>,
    tau: &[f64],
    reflectors: usize,
    target: &Mat<f64>,
    adjoint: bool,
) -> Mat<f64> {
    if reflectors == 0 || target.ncols() == 0 {
        return target.clone();
    }
    let v = explicit_v_f64(packed, reflectors);
    let t = cpu_larft_f64(&v, &tau[..reflectors]);
    let w = v.as_ref().transpose() * target.as_ref();
    let w2 = if adjoint {
        t.as_ref().transpose() * w.as_ref()
    } else {
        t.as_ref() * w.as_ref()
    };
    target - &(v.as_ref() * w2.as_ref())
}

/// Blocked application `(I - V_r op(T_r) V_r^H) * target` matching the 3-GEMM CUDA path.
fn apply_blocked_c64(
    packed: &Mat<Complex64>,
    tau: &[Complex64],
    reflectors: usize,
    target: &Mat<Complex64>,
    adjoint: bool,
) -> Mat<Complex64> {
    if reflectors == 0 || target.ncols() == 0 {
        return target.clone();
    }
    let v = explicit_v_c64(packed, reflectors);
    let t = cpu_larft_c64(&v, &tau[..reflectors]);
    let w = v.as_ref().adjoint() * target.as_ref();
    let w2 = if adjoint {
        t.as_ref().adjoint() * w.as_ref()
    } else {
        t.as_ref() * w.as_ref()
    };
    target - &(v.as_ref() * w2.as_ref())
}

/// Sequential forward product `H_0 H_1 ... H_{r-1} * target` for `f64`.
fn apply_sequential_forward_f64(
    packed: &Mat<f64>,
    tau: &[f64],
    reflectors: usize,
    target: &Mat<f64>,
) -> Mat<f64> {
    let mut out = target.clone();
    if reflectors == 0 || out.ncols() == 0 {
        return out;
    }
    let v = explicit_v_f64(packed, reflectors);
    for j in (0..reflectors).rev() {
        let v_j = v.as_ref().subcols(j, 1);
        let proj = v_j.transpose() * out.as_ref();
        let update = v_j * proj.as_ref();
        for col in 0..out.ncols() {
            for row in 0..out.nrows() {
                out[(row, col)] -= tau[j] * update[(row, col)];
            }
        }
    }
    out
}

/// Sequential forward product `H_0 H_1 ... H_{r-1} * target` for `Complex64`.
fn apply_sequential_forward_c64(
    packed: &Mat<Complex64>,
    tau: &[Complex64],
    reflectors: usize,
    target: &Mat<Complex64>,
) -> Mat<Complex64> {
    let mut out = target.clone();
    if reflectors == 0 || out.ncols() == 0 {
        return out;
    }
    let v = explicit_v_c64(packed, reflectors);
    for j in (0..reflectors).rev() {
        let v_j = v.as_ref().subcols(j, 1);
        let proj = v_j.adjoint() * out.as_ref();
        let update = v_j * proj.as_ref();
        for col in 0..out.ncols() {
            for row in 0..out.nrows() {
                out[(row, col)] -= tau[j] * update[(row, col)];
            }
        }
    }
    out
}

fn extract_r_f64(packed: &Mat<f64>) -> Mat<f64> {
    let k = packed.nrows().min(packed.ncols());
    Mat::from_fn(k, packed.ncols(), |row, col| {
        if row <= col {
            packed[(row, col)]
        } else {
            0.0
        }
    })
}

fn extract_r_c64(packed: &Mat<Complex64>) -> Mat<Complex64> {
    let k = packed.nrows().min(packed.ncols());
    Mat::from_fn(k, packed.ncols(), |row, col| {
        if row <= col {
            packed[(row, col)]
        } else {
            Complex64::new(0.0, 0.0)
        }
    })
}

fn apply_positive_gauge_q_f64(q: &Mat<f64>, r: &Mat<f64>, start: usize) -> Mat<f64> {
    let k = r.nrows();
    let mut out = q.clone();
    for col in 0..out.ncols() {
        let diag_idx = start + col;
        if diag_idx < k && r[(diag_idx, diag_idx)] < 0.0 {
            for row in 0..out.nrows() {
                out[(row, col)] = -out[(row, col)];
            }
        }
    }
    out
}

fn apply_positive_gauge_q_c64(
    q: &Mat<Complex64>,
    r: &Mat<Complex64>,
    start: usize,
) -> Mat<Complex64> {
    let k = r.nrows();
    let mut out = q.clone();
    for col in 0..out.ncols() {
        let diag_idx = start + col;
        if diag_idx < k {
            let d = r[(diag_idx, diag_idx)];
            let norm = d.norm();
            if norm != 0.0 {
                let phase = d / norm;
                for row in 0..out.nrows() {
                    out[(row, col)] *= phase;
                }
            }
        }
    }
    out
}

fn max_diff_f64(lhs: &Mat<f64>, rhs: &Mat<f64>) -> f64 {
    assert_eq!(lhs.nrows(), rhs.nrows());
    assert_eq!(lhs.ncols(), rhs.ncols());
    let mut max_err = 0.0_f64;
    for col in 0..lhs.ncols() {
        for row in 0..lhs.nrows() {
            max_err = max_err.max((lhs[(row, col)] - rhs[(row, col)]).abs());
        }
    }
    max_err
}

fn max_diff_c64(lhs: &Mat<Complex64>, rhs: &Mat<Complex64>) -> f64 {
    assert_eq!(lhs.nrows(), rhs.nrows());
    assert_eq!(lhs.ncols(), rhs.ncols());
    let mut max_err = 0.0_f64;
    for col in 0..lhs.ncols() {
        for row in 0..lhs.nrows() {
            max_err = max_err.max((lhs[(row, col)] - rhs[(row, col)]).norm());
        }
    }
    max_err
}

#[test]
fn forward_q_reflector_count_covers_prefix_interior_complement_empty_and_zero_rank() {
    // Tall 6x4 (k = 4): prefix, interior, thin, straddling, complement, full, empty.
    assert_eq!(forward_q_reflector_count(4, 0), 0);
    assert_eq!(forward_q_reflector_count(4, 1), 1);
    assert_eq!(forward_q_reflector_count(4, 3), 3);
    assert_eq!(forward_q_reflector_count(4, 4), 4);
    assert_eq!(forward_q_reflector_count(4, 5), 4);
    assert_eq!(forward_q_reflector_count(4, 6), 4);

    // Wide 3x5 (k = 3) and square 4x4 (k = 4).
    assert_eq!(forward_q_reflector_count(3, 2), 2);
    assert_eq!(forward_q_reflector_count(3, 3), 3);

    // Zero-rank (k = 0): m x 0 or 0 x n.
    assert_eq!(forward_q_reflector_count(0, 0), 0);
    assert_eq!(forward_q_reflector_count(0, 1), 0);
    assert_eq!(forward_q_reflector_count(0, 5), 0);

    // Issue #3110 benchmark shape: 512x256 (k = 256), prefix 0..8 -> 8 reflectors.
    assert_eq!(forward_q_reflector_count(256, 8), 8);
    assert_eq!(forward_q_reflector_count(256, 256), 256);
    assert_eq!(forward_q_reflector_count(256, 512), 256);
}

#[test]
fn householder_prefix_truncation_algebra_matches_full_product_f64_and_complex() {
    // CPU algebraic reference: checks Forward/Columnwise Householder algebra for f64
    // and Complex64 across every valid column range `0 <= start <= end <= m`, not
    // the CUDA execution path.
    let shapes = [(5, 3), (6, 4), (4, 4), (3, 5), (3, 0), (0, 3), (0, 0)];

    for (m, n) in shapes {
        let k = m.min(n);

        // --- f64 ---
        let a = f64_matrix(m, n, 0);
        let (packed, tau) = cpu_geqrf_f64(&a);
        let r_mat = extract_r_f64(&packed);
        let eye_m = shifted_identity_f64(m, 0, m);
        let full_q_blocked = apply_blocked_f64(&packed, &tau, k, &eye_m, false);
        let full_q_seq = apply_sequential_forward_f64(&packed, &tau, k, &eye_m);
        assert!(
            max_diff_f64(&full_q_blocked, &full_q_seq) < 1e-12,
            "f64 ({m}x{n}): blocked and sequential full Q must agree"
        );
        let gram = full_q_blocked.as_ref().transpose() * full_q_blocked.as_ref();
        assert!(
            max_diff_f64(&gram, &eye_m) < 1e-12,
            "f64 ({m}x{n}): full Q must be orthonormal"
        );
        let q_thin = full_q_blocked.as_ref().subcols(0, k);
        let recon = q_thin * r_mat.as_ref();
        assert!(
            max_diff_f64(&recon, &a) < 1e-12,
            "f64 ({m}x{n}): Q_thin * R must reconstruct A"
        );

        let full_q_gauged = apply_positive_gauge_q_f64(&full_q_blocked, &r_mat, 0);
        for start in 0..=m {
            for end in start..=m {
                let seed = shifted_identity_f64(m, start, end);
                let trunc_count = forward_q_reflector_count(k, end);
                let q_trunc = apply_blocked_f64(&packed, &tau, trunc_count, &seed, false);
                let q_full = apply_blocked_f64(&packed, &tau, k, &seed, false);
                let q_slice = full_q_blocked
                    .as_ref()
                    .subcols(start, end - start)
                    .to_owned();
                assert!(
                    max_diff_f64(&q_trunc, &q_full) < 1e-12,
                    "f64 ({m}x{n}) range {start}..{end}: truncated ({trunc_count}) vs full ({k})"
                );
                assert!(
                    max_diff_f64(&q_trunc, &q_slice) < 1e-12,
                    "f64 ({m}x{n}) range {start}..{end}: truncated vs full-Q slice"
                );
                let q_trunc_gauged = apply_positive_gauge_q_f64(&q_trunc, &r_mat, start);
                let q_gauged_slice = full_q_gauged
                    .as_ref()
                    .subcols(start, end - start)
                    .to_owned();
                assert!(
                    max_diff_f64(&q_trunc_gauged, &q_gauged_slice) < 1e-12,
                    "f64 ({m}x{n}) range {start}..{end}: PositiveDiagonal gauge mismatch"
                );
            }
        }
        // Negative control: the adjoint path on a general block MUST keep all `k` reflectors.
        // Use `r = 1` so at least one nontrivial reflector (`H_1`, acting on rows `1..m`) is
        // dropped even for real square/wide matrices where the final `m - 1` real reflector
        // has `tau == 0`.
        if m >= 3 && k >= 2 {
            let block = f64_matrix(m, 2, 17);
            let adj_full = apply_blocked_f64(&packed, &tau, k, &block, true);
            let adj_trunc = apply_blocked_f64(&packed, &tau, 1, &block, true);
            assert!(
                max_diff_f64(&adj_full, &adj_trunc) > 1e-3,
                "f64 ({m}x{n}): truncating adjoint reflectors should alter Q^T B"
            );
        }

        // --- Complex64 ---
        let ac = c64_matrix(m, n, 0);
        let (packed_c, tau_c) = cpu_geqrf_c64(&ac);
        let r_mat_c = extract_r_c64(&packed_c);
        let eye_mc = shifted_identity_c64(m, 0, m);
        let full_qc_blocked = apply_blocked_c64(&packed_c, &tau_c, k, &eye_mc, false);
        let full_qc_seq = apply_sequential_forward_c64(&packed_c, &tau_c, k, &eye_mc);
        assert!(
            max_diff_c64(&full_qc_blocked, &full_qc_seq) < 1e-12,
            "c64 ({m}x{n}): blocked and sequential full Q must agree"
        );
        let gram_c = full_qc_blocked.as_ref().adjoint() * full_qc_blocked.as_ref();
        assert!(
            max_diff_c64(&gram_c, &eye_mc) < 1e-12,
            "c64 ({m}x{n}): full Q must be unitary"
        );
        let qc_thin = full_qc_blocked.as_ref().subcols(0, k);
        let recon_c = qc_thin * r_mat_c.as_ref();
        assert!(
            max_diff_c64(&recon_c, &ac) < 1e-12,
            "c64 ({m}x{n}): Q_thin * R must reconstruct A"
        );

        let full_qc_gauged = apply_positive_gauge_q_c64(&full_qc_blocked, &r_mat_c, 0);
        for start in 0..=m {
            for end in start..=m {
                let seed = shifted_identity_c64(m, start, end);
                let trunc_count = forward_q_reflector_count(k, end);
                let q_trunc = apply_blocked_c64(&packed_c, &tau_c, trunc_count, &seed, false);
                let q_full = apply_blocked_c64(&packed_c, &tau_c, k, &seed, false);
                let q_slice = full_qc_blocked
                    .as_ref()
                    .subcols(start, end - start)
                    .to_owned();
                assert!(
                    max_diff_c64(&q_trunc, &q_full) < 1e-12,
                    "c64 ({m}x{n}) range {start}..{end}: truncated ({trunc_count}) vs full ({k})"
                );
                assert!(
                    max_diff_c64(&q_trunc, &q_slice) < 1e-12,
                    "c64 ({m}x{n}) range {start}..{end}: truncated vs full-Q slice"
                );
                let q_trunc_gauged = apply_positive_gauge_q_c64(&q_trunc, &r_mat_c, start);
                let q_gauged_slice = full_qc_gauged
                    .as_ref()
                    .subcols(start, end - start)
                    .to_owned();
                assert!(
                    max_diff_c64(&q_trunc_gauged, &q_gauged_slice) < 1e-12,
                    "c64 ({m}x{n}) range {start}..{end}: PositiveDiagonal gauge mismatch"
                );
            }
        }
        // Negative control: the adjoint path on a general block MUST keep all `k` reflectors.
        if m >= 3 && k >= 2 {
            let block = c64_matrix(m, 2, 17);
            let adj_full = apply_blocked_c64(&packed_c, &tau_c, k, &block, true);
            let adj_trunc = apply_blocked_c64(&packed_c, &tau_c, 1, &block, true);
            assert!(
                max_diff_c64(&adj_full, &adj_trunc) > 1e-3,
                "c64 ({m}x{n}): truncating adjoint reflectors should alter Q^H B"
            );
        }
    }
}
