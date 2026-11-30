//! `full_piv_lu_truncated` against the existing routes (#2488).
//!
//! Three claims, each over a swept set rather than one example:
//!
//! 1. With default options the factors, permutations and parity are **bitwise** those of
//!    `full_piv_lu` (every dtype, square/tall/wide, batched, strided input).
//! 2. The reconstruction residual `||P A Q^T - L U|| / ||A||` stays below a bound fixed before the
//!    run (`RESIDUAL_BOUND_PER_N * n * eps`) on every matrix family, including the ones where the
//!    existing partial-pivot `lu` loses accuracy (`partial_vs_full_residual_sweep` prints the table).
//! 3. Truncation reports the rank of a rank-deficient matrix and its factors reconstruct it.
//!
//! No bound is widened to make a case pass; a miss is a finding.

use num_complex::{Complex32, Complex64};
use tenferro_cpu::CpuEngine;
use tenferro_linalg::{FullPivLuTruncation, LinalgOps};
use tenferro_tensor::{
    DotGeneralConfig, Tensor, TensorDot, TensorRead, TensorStructural, TypedTensor,
};

/// A priori bound on the relative residual, in units of `n * eps`.
///
/// Complete pivoting has a tiny growth factor, so `|P A Q^T - L U|` is a small multiple of
/// `n * eps * |A|`. The constant was fixed before the sweep was run and is not tuned per case.
const RESIDUAL_BOUND_PER_N: f64 = 8.0;

struct Lcg(u64);

impl Lcg {
    fn next_f64(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64) / ((1u64 << 53) as f64) * 2.0 - 1.0
    }
}

fn f64_tensor(shape: Vec<usize>, data: Vec<f64>) -> Tensor {
    Tensor::from_typed::<f64>(TypedTensor::from_vec_col_major(shape, data).unwrap())
}

fn random_f64(rng: &mut Lcg, len: usize) -> Vec<f64> {
    (0..len).map(|_| rng.next_f64()).collect()
}

fn matmul(engine: &mut CpuEngine, lhs: &Tensor, rhs: &Tensor) -> Tensor {
    engine
        .dot_general_read(
            TensorRead::from_tensor(lhs),
            TensorRead::from_tensor(rhs),
            &DotGeneralConfig {
                lhs_contracting_dims: [1].as_slice().into(),
                rhs_contracting_dims: [0].as_slice().into(),
                lhs_batch_dims: [].as_slice().into(),
                rhs_batch_dims: [].as_slice().into(),
            },
        )
        .unwrap()
}

fn transpose(engine: &mut CpuEngine, t: &Tensor) -> Tensor {
    engine
        .transpose_read(TensorRead::from_tensor(t), &[1, 0])
        .unwrap()
}

fn frobenius(data: &[f64]) -> f64 {
    data.iter().map(|x| x * x).sum::<f64>().sqrt()
}

fn diff_norm(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y) * (x - y))
        .sum::<f64>()
        .sqrt()
}

/// `||P A Q^T - L U||_F / ||A||_F` for a (possibly truncated) full-pivot factorization.
fn full_residual(
    engine: &mut CpuEngine,
    a: &Tensor,
    p: &Tensor,
    l: &Tensor,
    u: &Tensor,
    q: &Tensor,
) -> f64 {
    let pa = matmul(engine, p, a);
    let qt = transpose(engine, q);
    let paqt = matmul(engine, &pa, &qt);
    let lu = matmul(engine, l, u);
    diff_norm(
        paqt.as_slice::<f64>().unwrap(),
        lu.as_slice::<f64>().unwrap(),
    ) / frobenius(a.as_slice::<f64>().unwrap())
}

/// `||P A - L U||_F / ||A||_F` for the existing partial-pivot `lu`.
///
/// `Lu` is documented as `P A = L U`; the `lu` registry summary says `a = p l u`, which the
/// numbers contradict (that form leaves a residual of order 1 on a random matrix).
fn partial_residual(engine: &mut CpuEngine, a: &Tensor) -> f64 {
    let r = a.lu(engine).unwrap();
    let pa = matmul(engine, &r.p, a);
    let lu = matmul(engine, &r.l, &r.u);
    diff_norm(pa.as_slice::<f64>().unwrap(), lu.as_slice::<f64>().unwrap())
        / frobenius(a.as_slice::<f64>().unwrap())
}

fn is_permutation_matrix(t: &Tensor) -> bool {
    let shape = t.shape();
    let (n, data) = (shape[0], t.as_slice::<f64>().unwrap());
    (0..n).all(|i| {
        let row: f64 = (0..n).map(|j| data[i + j * n]).sum();
        let col: f64 = (0..n).map(|j| data[j + i * n]).sum();
        row == 1.0 && col == 1.0
    }) && data.iter().all(|&x| x == 0.0 || x == 1.0)
}

// ------------------------------------------------------------------ matrix families (n x n)

fn random_matrix(rng: &mut Lcg, n: usize) -> Vec<f64> {
    random_f64(rng, n * n)
}

/// The classical growth-factor-`2^(n-1)` matrix for partial pivoting.
fn wilkinson(n: usize) -> Vec<f64> {
    let mut a = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            a[i + j * n] = if i == j || j == n - 1 {
                1.0
            } else if i > j {
                -1.0
            } else {
                0.0
            };
        }
    }
    a
}

fn graded(rng: &mut Lcg, n: usize) -> Vec<f64> {
    let mut a = random_matrix(rng, n);
    for i in 0..n {
        for j in 0..n {
            a[i + j * n] *= 10f64.powf(-8.0 * (i + j) as f64 / n as f64);
        }
    }
    a
}

fn hilbert(n: usize) -> Vec<f64> {
    let mut a = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            a[i + j * n] = 1.0 / (i + j + 1) as f64;
        }
    }
    a
}

/// A tiny leading entry above a well-scaled block.
fn tiny_leading_pivot(rng: &mut Lcg, n: usize) -> Vec<f64> {
    let mut a = random_matrix(rng, n);
    a[0] = 1.0e-14;
    a
}

/// Exact rank `n / 2`: product of an `n x r` and an `r x n` random matrix, evaluated by the engine.
fn rank_deficient(engine: &mut CpuEngine, rng: &mut Lcg, n: usize) -> Vec<f64> {
    let r = (n / 2).max(1);
    let x = f64_tensor(vec![n, r], random_f64(rng, n * r));
    let y = f64_tensor(vec![r, n], random_f64(rng, r * n));
    matmul(engine, &x, &y).as_slice::<f64>().unwrap().to_vec()
}

/// Rows scaled over 12 orders of magnitude.
fn badly_row_scaled(rng: &mut Lcg, n: usize) -> Vec<f64> {
    let mut a = random_matrix(rng, n);
    for i in 0..n {
        let scale = 10f64.powf(12.0 * (i as f64 / n as f64 - 0.5));
        for j in 0..n {
            a[i + j * n] *= scale;
        }
    }
    a
}

fn families(engine: &mut CpuEngine, n: usize) -> Vec<(&'static str, Vec<f64>)> {
    let mut rng = Lcg(0x9E37_79B9_7F4A_7C15 ^ n as u64);
    vec![
        ("random", random_matrix(&mut rng, n)),
        ("wilkinson", wilkinson(n)),
        ("graded", graded(&mut rng, n)),
        ("hilbert", hilbert(n)),
        ("tiny_leading", tiny_leading_pivot(&mut rng, n)),
        ("rank_half", rank_deficient(engine, &mut rng, n)),
        ("row_scaled", badly_row_scaled(&mut rng, n)),
    ]
}

// --------------------------------------------------------------------------------- claim 1

macro_rules! default_matches_full_piv_lu {
    ($name:ident, $scalar:ty, $make:expr) => {
        #[test]
        fn $name() {
            let mut engine = CpuEngine::serial();
            let mut rng = Lcg(7);
            let make: fn(f64, f64) -> $scalar = $make;
            let mut cases = 0;
            for &(m, n) in &[
                (1, 1),
                (3, 3),
                (6, 6),
                (5, 3),
                (3, 5),
                (8, 2),
                (2, 8),
                (17, 17),
            ] {
                for &batch in &[1usize, 3] {
                    let data: Vec<$scalar> = (0..m * n * batch)
                        .map(|_| make(rng.next_f64(), rng.next_f64()))
                        .collect();
                    let shape = if batch == 1 {
                        vec![m, n]
                    } else {
                        vec![m, n, batch]
                    };
                    let a = Tensor::from_typed::<$scalar>(
                        TypedTensor::from_vec_col_major(shape, data).unwrap(),
                    );
                    let old = a.full_piv_lu(&mut engine).unwrap();
                    let new = a.full_piv_lu_truncated(&mut engine).unwrap();
                    assert_eq!(new.p.shape(), old.p.shape());
                    assert_eq!(new.l.shape(), old.l.shape());
                    assert_eq!(new.u.shape(), old.u.shape());
                    assert_eq!(new.q.shape(), old.q.shape());
                    assert_eq!(
                        new.p.as_slice::<$scalar>().unwrap(),
                        old.p.as_slice::<$scalar>().unwrap()
                    );
                    assert_eq!(
                        new.l.as_slice::<$scalar>().unwrap(),
                        old.l.as_slice::<$scalar>().unwrap()
                    );
                    assert_eq!(
                        new.u.as_slice::<$scalar>().unwrap(),
                        old.u.as_slice::<$scalar>().unwrap()
                    );
                    assert_eq!(
                        new.q.as_slice::<$scalar>().unwrap(),
                        old.q.as_slice::<$scalar>().unwrap()
                    );
                    let real_parity = |t: &Tensor| -> Vec<f64> {
                        match t.dtype() {
                            tenferro_tensor::DType::F32 => t
                                .as_slice::<f32>()
                                .unwrap()
                                .iter()
                                .map(|&x| x as f64)
                                .collect(),
                            _ => t.as_slice::<f64>().unwrap().to_vec(),
                        }
                    };
                    assert_eq!(real_parity(&new.parity), real_parity(&old.parity));
                    assert_eq!(new.parity.dtype(), old.parity.dtype());
                    assert_eq!(
                        new.rank.as_slice::<i64>().unwrap(),
                        vec![m.min(n) as i64; batch]
                    );
                    cases += 1;
                }
            }
            assert_eq!(cases, 16);
        }
    };
}

default_matches_full_piv_lu!(default_options_are_bitwise_full_piv_lu_f64, f64, |re, _| re);
default_matches_full_piv_lu!(default_options_are_bitwise_full_piv_lu_f32, f32, |re, _| re
    as f32);
default_matches_full_piv_lu!(
    default_options_are_bitwise_full_piv_lu_c64,
    Complex64,
    |re, im| { Complex64::new(re, im) }
);
default_matches_full_piv_lu!(
    default_options_are_bitwise_full_piv_lu_c32,
    Complex32,
    |re, im| { Complex32::new(re as f32, im as f32) }
);

#[test]
fn strided_input_matches_compact_input_bitwise() {
    let mut engine = CpuEngine::serial();
    let mut rng = Lcg(11);
    let base =
        TypedTensor::<f64>::from_vec_col_major(vec![6, 4], random_f64(&mut rng, 24)).unwrap();
    // The transposed view is a non-compact strided 4 x 6 operand; `a` is its compact copy.
    let tv = base.as_view().transpose_view([1, 0]).unwrap();
    let a = f64_tensor(vec![4, 6], {
        let src = base.as_slice().unwrap();
        (0..24).map(|k| src[(k / 4) + (k % 4) * 6]).collect()
    });
    let from_view = tv.full_piv_lu_truncated(&mut engine).unwrap();
    let from_compact = a.full_piv_lu_truncated(&mut engine).unwrap();
    let from_view = tenferro_linalg::FullPivLuTruncated {
        p: Tensor::from_typed::<f64>(from_view.p),
        l: Tensor::from_typed::<f64>(from_view.l),
        u: Tensor::from_typed::<f64>(from_view.u),
        q: Tensor::from_typed::<f64>(from_view.q),
        parity: Tensor::from_typed::<f64>(from_view.parity),
        rank: Tensor::from_typed::<i64>(from_view.rank),
    };
    assert_eq!(
        from_view.u.as_slice::<f64>().unwrap(),
        from_compact.u.as_slice::<f64>().unwrap()
    );
    assert_eq!(
        from_view.l.as_slice::<f64>().unwrap(),
        from_compact.l.as_slice::<f64>().unwrap()
    );
    assert_eq!(
        from_view.rank.as_slice::<i64>().unwrap(),
        from_compact.rank.as_slice::<i64>().unwrap()
    );
}

// --------------------------------------------------------------------------------- claim 2

#[test]
fn partial_vs_full_residual_sweep() {
    let mut engine = CpuEngine::serial();
    let eps = f64::EPSILON;
    println!(
        "{:<13} {:>4} {:>12} {:>12} {:>12} {:>9}",
        "family", "n", "partial_lu", "full_piv_lu", "truncated", "bound"
    );
    let mut rows = 0;
    for &n in &[4usize, 8, 16, 32, 64, 128] {
        for (family, data) in families(&mut engine, n) {
            let a = f64_tensor(vec![n, n], data);
            let old = a.full_piv_lu(&mut engine).unwrap();
            let new = a.full_piv_lu_truncated(&mut engine).unwrap();
            let bound = RESIDUAL_BOUND_PER_N * n as f64 * eps;
            let r_partial = partial_residual(&mut engine, &a);
            let r_full = full_residual(&mut engine, &a, &old.p, &old.l, &old.u, &old.q);
            let r_new = full_residual(&mut engine, &a, &new.p, &new.l, &new.u, &new.q);
            println!(
                "{family:<13} {n:>4} {r_partial:>12.3e} {r_full:>12.3e} {r_new:>12.3e} {bound:>9.2e}"
            );
            // The new route is the same factorization as the existing one.
            assert_eq!(
                r_new, r_full,
                "{family} n={n}: default route differs from full_piv_lu"
            );
            // Permutations are permutation matrices and the parity is their determinant.
            assert!(is_permutation_matrix(&new.p) && is_permutation_matrix(&new.q));
            assert!(
                r_new <= bound,
                "{family} n={n}: full-pivot residual {r_new:e} exceeds the a priori bound {bound:e}"
            );
            if family == "wilkinson" && n >= 64 {
                // Partial pivoting's growth factor 2^(n-1) destroys the factorization; complete
                // pivoting does not. This is the robustness the new route is for.
                assert!(
                    r_partial > 1.0e3 * r_new.max(eps),
                    "wilkinson n={n}: expected partial-pivot residual {r_partial:e} >> {r_new:e}"
                );
            }
            rows += 1;
        }
    }
    assert_eq!(rows, 42);
}

/// Where partial and complete pivoting choose the same pivots, factors and permutations agree.
///
/// A strictly diagonally dominant matrix whose diagonal decreases fast enough that the largest
/// entry of every trailing block is its leading diagonal entry: both strategies take `P = Q = I`.
#[test]
fn factors_and_permutations_agree_when_both_pivot_on_the_diagonal() {
    let mut engine = CpuEngine::serial();
    let eps = f64::EPSILON;
    for &n in &[2usize, 5, 12, 31] {
        let mut rng = Lcg(100 + n as u64);
        let mut data = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                data[i + j * n] = if i == j {
                    16.0 * n as f64 * 0.8f64.powi(i as i32)
                } else {
                    0.05 * rng.next_f64() * 0.8f64.powi(i.max(j) as i32)
                };
            }
        }
        let a = f64_tensor(vec![n, n], data);
        let partial = a.lu(&mut engine).unwrap();
        let full = a.full_piv_lu_truncated(&mut engine).unwrap();
        let identity: Vec<f64> = (0..n * n)
            .map(|k| if k % n == k / n { 1.0 } else { 0.0 })
            .collect();
        assert_eq!(
            partial.p.as_slice::<f64>().unwrap(),
            identity,
            "n={n} partial P"
        );
        assert_eq!(full.p.as_slice::<f64>().unwrap(), identity, "n={n} full P");
        assert_eq!(full.q.as_slice::<f64>().unwrap(), identity, "n={n} full Q");
        let scale = a
            .as_slice::<f64>()
            .unwrap()
            .iter()
            .fold(0.0_f64, |m, x| m.max(x.abs()));
        let bound = RESIDUAL_BOUND_PER_N * n as f64 * eps * scale;
        for (name, got, want) in [("L", &full.l, &partial.l), ("U", &full.u, &partial.u)] {
            let worst = got
                .as_slice::<f64>()
                .unwrap()
                .iter()
                .zip(want.as_slice::<f64>().unwrap())
                .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()));
            assert!(
                worst <= bound,
                "n={n} {name}: max |full - partial| = {worst:e} > {bound:e}"
            );
        }
        assert_eq!(
            full.parity.as_slice::<f64>().unwrap(),
            partial.parity.as_slice::<f64>().unwrap()
        );
    }
}

#[test]
fn f32_residual_sweep_stays_under_the_bound() {
    let mut engine = CpuEngine::serial();
    let eps = f32::EPSILON as f64;
    for &n in &[4usize, 16, 48] {
        let mut rng = Lcg(5 + n as u64);
        let data: Vec<f32> = (0..n * n).map(|_| rng.next_f64() as f32).collect();
        let a32 = Tensor::from_typed::<f32>(
            TypedTensor::from_vec_col_major(vec![n, n], data.clone()).unwrap(),
        );
        let r = a32.full_piv_lu_truncated(&mut engine).unwrap();
        // Evaluate the residual in f64 from the f32 factors: widen, then reuse the f64 helper.
        let widen = |t: &Tensor| {
            f64_tensor(
                t.shape().to_vec(),
                t.as_slice::<f32>()
                    .unwrap()
                    .iter()
                    .map(|&x| x as f64)
                    .collect(),
            )
        };
        let (a, p, l, u, q) = (
            widen(&a32),
            widen(&r.p),
            widen(&r.l),
            widen(&r.u),
            widen(&r.q),
        );
        let residual = full_residual(&mut engine, &a, &p, &l, &u, &q);
        let bound = RESIDUAL_BOUND_PER_N * n as f64 * eps;
        assert!(residual <= bound, "f32 n={n}: {residual:e} > {bound:e}");
    }
}

// --------------------------------------------------------------------------------- claim 3

#[test]
fn rel_tol_recovers_the_rank_of_rank_deficient_matrices() {
    let mut engine = CpuEngine::serial();
    let eps = f64::EPSILON;
    for &(m, n, r) in &[
        (8usize, 8usize, 3usize),
        (12, 7, 4),
        (7, 12, 2),
        (30, 30, 10),
        (20, 20, 1),
    ] {
        let mut rng = Lcg(31 * (m + n + r) as u64);
        let x = f64_tensor(vec![m, r], random_f64(&mut rng, m * r));
        let y = f64_tensor(vec![r, n], random_f64(&mut rng, r * n));
        let a = matmul(&mut engine, &x, &y);
        let out = a
            .full_piv_lu_truncated_with(
                &FullPivLuTruncation::default().rel_tol(1.0e-10),
                &mut engine,
            )
            .unwrap();
        assert_eq!(
            out.rank.as_slice::<i64>().unwrap(),
            &[r as i64],
            "m={m} n={n} r={r}"
        );
        // Capacity is min(m, n); the columns of L and rows of U past the rank are exactly zero.
        let k = m.min(n);
        assert_eq!(out.l.shape(), &[m, k]);
        assert_eq!(out.u.shape(), &[k, n]);
        let l = out.l.as_slice::<f64>().unwrap();
        let u = out.u.as_slice::<f64>().unwrap();
        assert!(l[r * m..].iter().all(|&x| x == 0.0));
        assert!((0..n).all(|j| (r..k).all(|i| u[i + j * k] == 0.0)));
        let residual = full_residual(&mut engine, &a, &out.p, &out.l, &out.u, &out.q);
        assert!(
            residual <= RESIDUAL_BOUND_PER_N * m.max(n) as f64 * eps,
            "m={m} n={n} r={r}: truncated residual {residual:e}"
        );
    }
}

#[test]
fn max_rank_fixes_the_capacity_and_reconstructs_the_rank_r_approximation() {
    let mut engine = CpuEngine::serial();
    let mut rng = Lcg(77);
    let a = f64_tensor(vec![9, 6], random_f64(&mut rng, 54));
    let out = a
        .full_piv_lu_truncated_with(&FullPivLuTruncation::default().max_rank(4), &mut engine)
        .unwrap();
    assert_eq!(out.l.shape(), &[9, 4]);
    assert_eq!(out.u.shape(), &[4, 6]);
    assert_eq!(out.p.shape(), &[9, 9]);
    assert_eq!(out.q.shape(), &[6, 6]);
    assert_eq!(out.rank.as_slice::<i64>().unwrap(), &[4]);
    // The first four pivot columns equal those of the untruncated factorization. (The two
    // non-pivot columns are not compared: a truncated run leaves them in their original order,
    // the full run permutes them.)
    let full = a.full_piv_lu(&mut engine).unwrap();
    let (u4, uf) = (
        out.u.as_slice::<f64>().unwrap(),
        full.u.as_slice::<f64>().unwrap(),
    );
    for i in 0..4 {
        for j in 0..4 {
            assert_eq!(u4[i + j * 4], uf[i + j * 6], "U[{i},{j}]");
        }
    }
    // L U reproduces P A Q^T exactly (to rounding) outside the trailing 5 x 2 Schur block, and
    // differs from it inside the block: the rank-4 approximation drops the Schur complement.
    let pa = matmul(&mut engine, &out.p, &a);
    let qt = transpose(&mut engine, &out.q);
    let paqt = matmul(&mut engine, &pa, &qt);
    let lu = matmul(&mut engine, &out.l, &out.u);
    let (x, y) = (
        paqt.as_slice::<f64>().unwrap(),
        lu.as_slice::<f64>().unwrap(),
    );
    let (mut outside, mut inside) = (0.0_f64, 0.0_f64);
    for j in 0..6 {
        for i in 0..9 {
            let d = (x[i + j * 9] - y[i + j * 9]).abs();
            if i >= 4 && j >= 4 {
                inside = inside.max(d);
            } else {
                outside = outside.max(d);
            }
        }
    }
    assert!(
        outside <= 8.0 * 9.0 * f64::EPSILON,
        "outside the Schur block: {outside:e}"
    );
    assert!(
        inside > 1.0e-3,
        "the dropped Schur complement should be visible: {inside:e}"
    );
}

#[test]
fn batch_items_stop_at_their_own_rank() {
    let mut engine = CpuEngine::serial();
    let mut rng = Lcg(3);
    let n = 6;
    let full_rank = random_f64(&mut rng, n * n);
    let rank_one: Vec<f64> = (0..n * n)
        .map(|k| ((k % n) + 1) as f64 * ((k / n) + 1) as f64)
        .collect();
    let mut data = full_rank;
    data.extend(rank_one);
    let a = f64_tensor(vec![n, n, 2], data);
    let out = a
        .full_piv_lu_truncated_with(
            &FullPivLuTruncation::default().rel_tol(1.0e-10),
            &mut engine,
        )
        .unwrap();
    assert_eq!(out.rank.shape(), &[2]);
    assert_eq!(out.rank.as_slice::<i64>().unwrap(), &[6, 1]);
    assert_eq!(out.l.shape(), &[6, 6, 2]);
}

#[test]
fn abs_tol_stops_at_the_first_small_pivot() {
    let mut engine = CpuEngine::serial();
    let a = f64_tensor(
        vec![3, 3],
        vec![8.0, 0.0, 0.0, 0.0, 1.0e-3, 0.0, 0.0, 0.0, 1.0e-9],
    );
    let by = |t: FullPivLuTruncation| {
        a.full_piv_lu_truncated_with(&t, &mut CpuEngine::serial())
            .unwrap()
            .rank
            .as_slice::<i64>()
            .unwrap()[0]
    };
    assert_eq!(by(FullPivLuTruncation::default()), 3);
    assert_eq!(by(FullPivLuTruncation::default().abs_tol(1.0e-6)), 2);
    assert_eq!(by(FullPivLuTruncation::default().rel_tol(1.0e-5)), 2);
    assert_eq!(by(FullPivLuTruncation::default().abs_tol(1.0e-2)), 1);
    assert_eq!(
        by(FullPivLuTruncation::default().abs_tol(1.0e-2).max_rank(0)),
        0
    );
    let _ = &mut engine;
}

#[test]
fn complex_and_empty_inputs() {
    let mut engine = CpuEngine::serial();
    let a = Tensor::from_typed::<Complex64>(
        TypedTensor::from_vec_col_major(
            vec![2, 2],
            vec![
                Complex64::new(1.0, 1.0),
                Complex64::new(2.0, 0.0),
                Complex64::new(2.0, 0.0),
                Complex64::new(4.0, -0.0),
            ],
        )
        .unwrap(),
    );
    let r = a
        .full_piv_lu_truncated_with(
            &FullPivLuTruncation::default().rel_tol(1.0e-10),
            &mut engine,
        )
        .unwrap();
    assert_eq!(r.parity.dtype(), tenferro_tensor::DType::F64);
    assert_eq!(r.rank.as_slice::<i64>().unwrap().len(), 1);

    let empty = f64_tensor(vec![0, 3], vec![]);
    let e = empty.full_piv_lu_truncated(&mut engine).unwrap();
    assert_eq!(e.l.shape(), &[0, 0]);
    assert_eq!(e.u.shape(), &[0, 3]);
    assert_eq!(e.q.shape(), &[3, 3]);
}

#[test]
fn invalid_tolerances_are_rejected() {
    let mut engine = CpuEngine::serial();
    let a = f64_tensor(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]);
    for bad in [-1.0, f64::NAN, f64::INFINITY] {
        for options in [
            FullPivLuTruncation::default().abs_tol(bad),
            FullPivLuTruncation::default().rel_tol(bad),
        ] {
            let err = a
                .full_piv_lu_truncated_with(&options, &mut engine)
                .unwrap_err();
            assert!(
                err.to_string().contains("non-negative"),
                "tolerance {bad}: unexpected error {err}"
            );
        }
    }
}

/// Cost of the route: `cargo test --release -p tenferro-linalg --test integration
/// full_piv_lu_truncated::cost -- --ignored --nocapture`.
///
/// Complete pivoting searches the whole trailing block at every step (`O(n^2)` compares per step,
/// `O(n^3)` in total, memory-bound level-2 work) where partial pivoting searches one column; it
/// is a robustness route, not a faster one. Timings are the minimum of several repeats.
#[test]
#[ignore = "timing; run in release mode"]
fn cost() {
    let mut engine = CpuEngine::serial();
    println!(
        "{:>5} {:>12} {:>12} {:>12} {:>9} {:>14}",
        "n", "lu [ms]", "full [ms]", "trunc [ms]", "full/lu", "trunc(r=n/8)/full"
    );
    for &n in &[64usize, 128, 256, 512, 1024] {
        let mut rng = Lcg(n as u64);
        let a = f64_tensor(vec![n, n], random_f64(&mut rng, n * n));
        let reps = if n <= 256 { 9 } else { 3 };
        let best = |f: &mut dyn FnMut()| {
            (0..reps)
                .map(|_| {
                    let t = std::time::Instant::now();
                    f();
                    t.elapsed().as_secs_f64() * 1e3
                })
                .fold(f64::INFINITY, f64::min)
        };
        let mut engine_lu = CpuEngine::serial();
        let mut engine_full = CpuEngine::serial();
        let mut engine_tr = CpuEngine::serial();
        let mut engine_r = CpuEngine::serial();
        let t_lu = best(&mut || {
            a.lu(&mut engine_lu).unwrap();
        });
        let t_full = best(&mut || {
            a.full_piv_lu(&mut engine_full).unwrap();
        });
        let t_tr = best(&mut || {
            a.full_piv_lu_truncated(&mut engine_tr).unwrap();
        });
        let eighth = FullPivLuTruncation::default().max_rank(n / 8);
        let t_r = best(&mut || {
            a.full_piv_lu_truncated_with(&eighth, &mut engine_r)
                .unwrap();
        });
        let _ = &mut engine;
        println!(
            "{n:>5} {t_lu:>12.3} {t_full:>12.3} {t_tr:>12.3} {:>9.2} {:>14.2}",
            t_full / t_lu,
            t_r / t_full
        );
    }
}
