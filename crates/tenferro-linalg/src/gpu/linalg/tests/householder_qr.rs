//! Host-side unit tests and CPU algebraic reference checks for compact-Householder
//! reflector truncation.
//!
//! The reference checks below verify the Forward/Columnwise Householder algebra on
//! the CPU (`f64` and `Complex64`) using explicit unitary reflector fixtures and
//! `faer::Mat` matrix operations (no handwritten scalar contraction loops), not
//! the CUDA execution path.

use super::super::{ensure_cuda_domain_metadata, forward_q_reflector_count};
use faer::Mat;
use num_complex::Complex64;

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

fn general_block_f64(m: usize, cols: usize) -> Mat<f64> {
    Mat::from_fn(m, cols, |row, col| {
        let r = (row + 17) as f64;
        let c = (col + 51) as f64;
        let sign = if (row + col).is_multiple_of(2) {
            1.0
        } else {
            -1.0
        };
        sign * (1.25 + 0.7 * r - 0.45 * c + 0.13 * r * c)
    })
}

fn general_block_c64(m: usize, cols: usize) -> Mat<Complex64> {
    Mat::from_fn(m, cols, |row, col| {
        let r = (row + 17) as f64;
        let c = (col + 51) as f64;
        Complex64::new(
            (0.71 * r - 0.53 * c + 0.2).cos(),
            (0.43 * r + 0.89 * c - 0.1).sin(),
        )
    })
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

/// Build a valid LAPACK/cuSOLVER Forward/Columnwise `(packed, tau)` fixture for `f64`.
///
/// The upper trapezoid of `packed` holds a general `R` with both positive and negative
/// diagonal entries (exercising `PositiveDiagonal` gauge). Each reflector column `v_j`
/// has `tau[j] = 2 / ||v_j||_2^2` when `j + 1 < m` (and `0.0` on a length-1 final real
/// column), making every `H_j = I - tau_j v_j v_j^T` exactly orthogonal.
fn reflector_fixture_f64(m: usize, n: usize) -> (Mat<f64>, Vec<f64>) {
    let k = m.min(n);
    let packed = Mat::from_fn(m, n, |row, col| {
        let r = (row + 1) as f64;
        let c = (col + 1) as f64;
        if row == col {
            let sign = if row.is_multiple_of(2) { -1.0 } else { 1.0 };
            sign * (1.5 + 0.35 * r)
        } else if row < col {
            0.6 * r - 0.4 * c + 0.11 * r * c
        } else {
            let sign = if (row + col).is_multiple_of(2) {
                1.0
            } else {
                -1.0
            };
            sign * (0.25 + 0.17 * r - 0.09 * c)
        }
    });
    let v_full = explicit_v_f64(&packed, k);
    let tau = (0..k)
        .map(|j| {
            if j + 1 >= m {
                0.0
            } else {
                let norm_sq = v_full.as_ref().col(j).squared_norm_l2();
                2.0 / norm_sq
            }
        })
        .collect();
    (packed, tau)
}

/// Build a valid LAPACK/cuSOLVER Forward/Columnwise `(packed, tau)` fixture for `Complex64`.
///
/// The upper trapezoid of `packed` holds a general complex `R` with non-real diagonal
/// entries (exercising complex `PositiveDiagonal` phasing). Each reflector scalar
/// `tau[j] = (2 cos(theta_j) / ||v_j||_2^2) * exp(i theta_j)` satisfies the exact
/// unitarity condition `tau_j + conj(tau_j) = |tau_j|^2 ||v_j||_2^2` with nonzero
/// imaginary part, making every `H_j = I - tau_j v_j v_j^H` exactly unitary.
fn reflector_fixture_c64(m: usize, n: usize) -> (Mat<Complex64>, Vec<Complex64>) {
    let k = m.min(n);
    let packed = Mat::from_fn(m, n, |row, col| {
        let r = (row + 1) as f64;
        let c = (col + 1) as f64;
        if row == col {
            let sign = if row.is_multiple_of(2) { -1.0 } else { 1.0 };
            Complex64::new(sign * (1.3 + 0.25 * r), 0.7 - 0.15 * r)
        } else if row < col {
            Complex64::new((0.5 * r - 0.3 * c).cos(), (0.4 * r + 0.6 * c).sin())
        } else {
            Complex64::new(
                0.2 * (0.7 * r - 0.4 * c).cos(),
                0.2 * (0.3 * r + 0.8 * c).sin(),
            )
        }
    });
    let v_full = explicit_v_c64(&packed, k);
    let tau = (0..k)
        .map(|j| {
            let norm_sq = v_full.as_ref().col(j).squared_norm_l2();
            let theta = 0.27 * ((j + 1) as f64);
            let scale = 2.0 * theta.cos() / norm_sq;
            Complex64::new(scale * theta.cos(), scale * theta.sin())
        })
        .collect();
    (packed, tau)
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
        let update = (v_j * proj.as_ref()) * faer::Scale(tau[j]);
        out = &out - &update;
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
        let update = (v_j * proj.as_ref()) * faer::Scale(tau[j]);
        out = &out - &update;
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

fn apply_positive_gauge_r_f64(r: &Mat<f64>) -> Mat<f64> {
    let mut out = r.clone();
    for row in 0..out.nrows() {
        if out[(row, row)] < 0.0 {
            for col in 0..out.ncols() {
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

fn apply_positive_gauge_r_c64(r: &Mat<Complex64>) -> Mat<Complex64> {
    let mut out = r.clone();
    for row in 0..out.nrows() {
        let d = out[(row, row)];
        let norm = d.norm();
        if norm != 0.0 {
            let phase_conj = (d / norm).conj();
            for col in 0..out.ncols() {
                out[(row, col)] *= phase_conj;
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
            let diff = (lhs[(row, col)] - rhs[(row, col)]).abs();
            assert!(diff.is_finite(), "non-finite f64 diff at ({row}, {col})");
            max_err = max_err.max(diff);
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
            let diff = (lhs[(row, col)] - rhs[(row, col)]).norm();
            assert!(diff.is_finite(), "non-finite c64 diff at ({row}, {col})");
            max_err = max_err.max(diff);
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
        let (packed, tau) = reflector_fixture_f64(m, n);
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
        let full_q_gauged = apply_positive_gauge_q_f64(&full_q_blocked, &r_mat, 0);
        let r_gauged = apply_positive_gauge_r_f64(&r_mat);
        let prod_raw = full_q_blocked.as_ref().subcols(0, k) * r_mat.as_ref();
        let prod_gauged = full_q_gauged.as_ref().subcols(0, k) * r_gauged.as_ref();
        assert!(
            max_diff_f64(&prod_raw, &prod_gauged) < 1e-12,
            "f64 ({m}x{n}): PositiveDiagonal gauge must preserve Q_thin * R"
        );
        for i in 0..k {
            assert!(r_gauged[(i, i)] >= 0.0);
        }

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
        if m >= 3 && k >= 2 {
            let block = general_block_f64(m, 2);
            let adj_full = apply_blocked_f64(&packed, &tau, k, &block, true);
            let adj_trunc = apply_blocked_f64(&packed, &tau, 1, &block, true);
            assert!(
                max_diff_f64(&adj_full, &adj_trunc) > 1e-3,
                "f64 ({m}x{n}): truncating adjoint reflectors should alter Q^T B"
            );
        }

        // --- Complex64 ---
        let (packed_c, tau_c) = reflector_fixture_c64(m, n);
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
        let full_qc_gauged = apply_positive_gauge_q_c64(&full_qc_blocked, &r_mat_c, 0);
        let r_gauged_c = apply_positive_gauge_r_c64(&r_mat_c);
        let prod_raw_c = full_qc_blocked.as_ref().subcols(0, k) * r_mat_c.as_ref();
        let prod_gauged_c = full_qc_gauged.as_ref().subcols(0, k) * r_gauged_c.as_ref();
        assert!(
            max_diff_c64(&prod_raw_c, &prod_gauged_c) < 1e-12,
            "c64 ({m}x{n}): PositiveDiagonal gauge must preserve Q_thin * R"
        );
        for i in 0..k {
            assert!(r_gauged_c[(i, i)].re >= -1e-12 && r_gauged_c[(i, i)].im.abs() < 1e-12);
        }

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
            let block = general_block_c64(m, 2);
            let adj_full = apply_blocked_c64(&packed_c, &tau_c, k, &block, true);
            let adj_trunc = apply_blocked_c64(&packed_c, &tau_c, 1, &block, true);
            assert!(
                max_diff_c64(&adj_full, &adj_trunc) > 1e-3,
                "c64 ({m}x{n}): truncating adjoint reflectors should alter Q^H B"
            );
        }
    }
}

#[derive(Debug)]
struct StubBackendStorage {
    family: &'static str,
    len: usize,
    domain: Option<tenferro_tensor::AllocationDomainId>,
    allocation_id: Option<tenferro_tensor::AllocationId>,
}

impl tenferro_tensor::BackendStorage<f64> for StubBackendStorage {
    fn backend_family(&self) -> &'static str {
        self.family
    }

    fn len(&self) -> usize {
        self.len
    }

    fn allocation_domain(&self) -> Option<tenferro_tensor::AllocationDomainId> {
        self.domain
    }

    fn allocation_id(&self) -> Option<tenferro_tensor::AllocationId> {
        self.allocation_id
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

fn stub_backend_tensor(
    family: &'static str,
    domain: Option<tenferro_tensor::AllocationDomainId>,
) -> tenferro_tensor::TypedTensor<f64> {
    let storage = StubBackendStorage {
        family,
        len: 4,
        domain,
        allocation_id: Some(tenferro_tensor::AllocationId::from_backend_id(1)),
    };
    tenferro_tensor::TypedTensor::<f64, tenferro_tensor::DynRank, tenferro_tensor::Gpu>::from_backend_buffer_col_major(
        vec![2, 2],
        tenferro_tensor::StorageBuffer::Backend(Box::new(storage)),
        tenferro_tensor::Placement::default(),
    )
    .expect("stub backend tensor")
    .into_dynamic()
}

#[test]
fn cuda_domain_metadata_check_rejects_foreign_domain_wrong_family_and_host() {
    let domain_a = tenferro_tensor::AllocationDomainId::fresh();
    let domain_b = tenferro_tensor::AllocationDomainId::fresh();
    assert_ne!(domain_a, domain_b);

    let matching = stub_backend_tensor("cuda", Some(domain_a));
    ensure_cuda_domain_metadata(domain_a, "householder_qr_q_columns", &matching)
        .expect("matching CUDA allocation domain should pass");

    let foreign = stub_backend_tensor("cuda", Some(domain_a));
    let err = ensure_cuda_domain_metadata(domain_b, "householder_qr_q_columns", &foreign)
        .expect_err("foreign CUDA allocation domain must be rejected");
    assert!(
        matches!(err, tenferro_tensor::Error::RuntimeState { .. }),
        "expected RuntimeState for foreign domain, got {err:?}"
    );
    assert!(
        err.to_string().contains("another runtime"),
        "unexpected foreign-domain error message: {err}"
    );

    let wrong_family = stub_backend_tensor("metal", Some(domain_a));
    let err = ensure_cuda_domain_metadata(domain_a, "householder_qr_q_columns", &wrong_family)
        .expect_err("non-CUDA backend family must be rejected");
    assert!(matches!(err, tenferro_tensor::Error::RuntimeState { .. }));

    let host = tenferro_tensor::TypedTensor::from_vec_col_major(vec![2, 2], vec![1.0; 4]).unwrap();
    let err = ensure_cuda_domain_metadata(domain_a, "householder_qr_q_columns", &host)
        .expect_err("host tensor must be rejected");
    assert!(matches!(err, tenferro_tensor::Error::RuntimeState { .. }));
}
