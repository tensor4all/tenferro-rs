//! `rocm_contract::contract` against the CPU contraction engine, on a real AMD device.
//!
//! Every device test is `#[ignore]`d (run with `--ignored`) so a machine without ROCm reports
//! "ignored", not a pass. Inputs are deterministic pseudo-random values; the oracle is
//! `cpueinsum`, the CPU contraction engine.
#![cfg(feature = "rocm")]

use cpueinsum::strided_view::{StridedView, StridedViewMut};
use cpueinsum::{einsum_into, EinsumSpec, Exec, Scalar};
use num_complex::Complex64;
use tenferro_linalg::rocm_contract::{contract, RocmContractError, RocmScalar};

fn fill(n: usize, seed: u64) -> Vec<f64> {
    let mut s = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 33) as f64 / (1u64 << 31) as f64) - 0.5
        })
        .collect()
}

fn col_major_strides(shape: &[usize]) -> Vec<isize> {
    shape
        .iter()
        .scan(1isize, |stride, &n| {
            let current = *stride;
            *stride *= n as isize;
            Some(current)
        })
        .collect()
}

/// Column-major CPU oracle for a two-operand `spec`: the output shape and values.
fn cpu_contract<T: Scalar + Default>(
    spec: &str,
    (ash, a): (&[usize], &[T]),
    (bsh, b): (&[usize], &[T]),
) -> (Vec<usize>, Vec<T>) {
    let (inputs, output) = spec.split_once("->").unwrap();
    let (lhs, rhs) = inputs.split_once(',').unwrap();
    let labels = |s: &str| s.bytes().map(i64::from).collect::<Vec<_>>();
    let shape: Vec<usize> = output
        .chars()
        .map(|c| match lhs.find(c) {
            Some(i) => ash[i],
            None => bsh[rhs.find(c).unwrap()],
        })
        .collect();
    let spec = EinsumSpec::new(&[&labels(lhs), &labels(rhs)], &labels(output), &[[0, 1]]).unwrap();
    let mut c = vec![T::default(); shape.iter().product()];
    let (sa, sb, sc) = (
        col_major_strides(ash),
        col_major_strides(bsh),
        col_major_strides(&shape),
    );
    let views = [
        StridedView::new(a, ash, &sa, 0).unwrap(),
        StridedView::new(b, bsh, &sb, 0).unwrap(),
    ];
    let mut out = StridedViewMut::new(&mut c, &shape, &sc, 0).unwrap();
    einsum_into(&mut Exec::serial(), &spec, &views, &mut out).unwrap();
    (shape, c)
}

/// Max |gpu - cpu| over entries, and the CPU max |entry| for scale.
fn compare_f64(
    spec: &str,
    ash: &[usize],
    bsh: &[usize],
) -> (f64, f64, tenferro_linalg::rocm_contract::RouteReport) {
    let a = fill(ash.iter().product(), 1);
    let b = fill(bsh.iter().product(), 2);
    let gpu = contract(spec, (ash, &a), (bsh, &b)).expect("rocm contraction");
    let (shape, cpu) = cpu_contract(spec, (ash, &a), (bsh, &b));
    assert_eq!(shape, gpu.shape, "{spec}");
    let err = cpu
        .iter()
        .zip(&gpu.data)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max);
    let scale = cpu.iter().map(|x| x.abs()).fold(0.0, f64::max);
    println!(
        "{spec} {ash:?} {bsh:?}: route {:?}, max|gpu-cpu| = {err:e}, max|cpu| = {scale:e}",
        gpu.report
    );
    (err, scale, gpu.report)
}

#[test]
#[ignore = "needs ROCm and an AMD device; run with --ignored"]
fn matmul_2x2_matches_cpu() {
    let (err, _, report) = compare_f64("ij,jk->ik", &[2, 2], &[2, 2]);
    assert_eq!(report.route, "rocblas-gemm");
    assert!(err <= 1e-14, "{err:e}");
}

#[test]
#[ignore = "needs ROCm and an AMD device; run with --ignored"]
fn matmul_2x2_known_values() {
    let c = contract(
        "ij,jk->ik",
        (&[2, 2], &[1.0_f64, 3.0, 2.0, 4.0]),
        (&[2, 2], &[5.0_f64, 7.0, 6.0, 8.0]),
    )
    .unwrap();
    assert_eq!(c.data, [19.0, 43.0, 22.0, 50.0]);
}

#[test]
#[ignore = "needs ROCm and an AMD device; run with --ignored"]
fn three_index_cases_match_cpu() {
    // Tolerance: k * eps(f64) * scale, with k the contracted extent (see the assertion).
    for (spec, ash, bsh) in [
        ("ijk,kl->ijl", vec![3, 4, 5], vec![5, 6]), // one contracted, 2 free on A
        ("ijk,jkl->il", vec![3, 4, 5], vec![4, 5, 6]), // two contracted labels
        ("bij,bjk->bik", vec![4, 3, 5], vec![4, 5, 2]), // batch label
        ("ijk,kjl->li", vec![3, 4, 5], vec![5, 4, 6]), // permuted contraction, transposed output
        ("ab,cb->ac", vec![7, 9], vec![8, 9]),      // implicit transpose of B
        ("i,j->ij", vec![3], vec![4]),              // outer product, k = 1
    ] {
        let (err, scale, report) = compare_f64(spec, &ash, &bsh);
        let tol = 1e-13 * (report.k as f64).max(1.0) * scale.max(1.0);
        assert!(err <= tol, "{spec}: {err:e} > {tol:e}");
    }
}

#[test]
#[ignore = "needs ROCm and an AMD device; run with --ignored"]
fn f32_and_c64_match_cpu() {
    let (ash, bsh) = ([5usize, 6], [6usize, 4]);
    // f32
    let a: Vec<f32> = fill(30, 3).iter().map(|&x| x as f32).collect();
    let b: Vec<f32> = fill(24, 4).iter().map(|&x| x as f32).collect();
    let gpu = contract("ij,jk->ik", (&ash, &a), (&bsh, &b)).unwrap();
    let (_, cpu) = cpu_contract("ij,jk->ik", (&ash, &a), (&bsh, &b));
    let err = cpu
        .iter()
        .zip(&gpu.data)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max);
    println!("f32 max|gpu-cpu| = {err:e}");
    assert!(err <= 1e-5, "{err:e}");
    // c64
    let re = fill(30, 5);
    let im = fill(30, 6);
    let a: Vec<Complex64> = re
        .iter()
        .zip(&im)
        .map(|(&r, &i)| Complex64::new(r, i))
        .collect();
    let re = fill(24, 7);
    let im = fill(24, 8);
    let b: Vec<Complex64> = re
        .iter()
        .zip(&im)
        .map(|(&r, &i)| Complex64::new(r, i))
        .collect();
    let gpu = contract("ij,jk->ik", (&ash, &a), (&bsh, &b)).unwrap();
    let (_, cpu) = cpu_contract("ij,jk->ik", (&ash, &a), (&bsh, &b));
    let err = cpu
        .iter()
        .zip(&gpu.data)
        .map(|(x, y)| (x - y).norm())
        .fold(0.0, f64::max);
    println!("c64 max|gpu-cpu| = {err:e}");
    assert!(err <= 1e-13, "{err:e}");
}

#[test]
fn trait_is_implemented_for_the_four_gemm_dtypes() {
    fn needs<T: RocmScalar>() {}
    needs::<f32>();
    needs::<f64>();
    needs::<num_complex::Complex32>();
    needs::<Complex64>();
}

#[test]
fn checked_shape_overflow_in_m_n_k_and_batch_returns_shape_error() {
    let cases: [(&str, &str, &[usize], &[usize]); 4] = [
        ("m", "ijk,kl->ijl", &[usize::MAX, 2, 1], &[1, 1]),
        ("n", "ik,kjl->ijl", &[1, 1], &[1, usize::MAX, 2]),
        ("k", "ijk,jkl->il", &[1, usize::MAX, 2], &[usize::MAX, 2, 1]),
        (
            "batch",
            "abij,abjk->abik",
            &[usize::MAX, 2, 1, 1],
            &[usize::MAX, 2, 1, 1],
        ),
    ];

    for (dim, spec, a_shape, b_shape) in cases {
        let err = contract::<f64>(spec, (a_shape, &[]), (b_shape, &[]))
            .expect_err("overflowing GEMM dimension must return a Shape error");
        match err {
            RocmContractError::Shape(msg) => {
                assert!(
                    msg.contains(dim) && msg.contains("overflow"),
                    "expected {dim} overflow message, got: {msg}"
                );
            }
            other => panic!("expected RocmContractError::Shape for {dim} overflow, got: {other:?}"),
        }
    }
}

#[test]
fn checked_shape_overflow_in_operand_and_output_len_returns_shape_error() {
    // Operand A element count overflows usize even though single-label m/n/k/batch fit.
    let err = contract::<f64>("ij,jk->ik", (&[usize::MAX, 2], &[]), (&[2, 2], &[0.0; 4]))
        .expect_err("overflowing operand A extent product must return a Shape error");
    match err {
        RocmContractError::Shape(msg) => {
            assert!(
                msg.contains("operand A") && msg.contains("overflow"),
                "expected operand A overflow message, got: {msg}"
            );
        }
        other => panic!("expected RocmContractError::Shape for operand A overflow, got: {other:?}"),
    }

    // Output element count (m * n * batch) overflows usize even when k == 0 gives empty operands.
    let half_plus_one = usize::MAX / 2 + 1;
    let err = contract::<f64>("ij,jk->ik", (&[half_plus_one, 0], &[]), (&[0, 2], &[]))
        .expect_err("overflowing output element count must return a Shape error");
    match err {
        RocmContractError::Shape(msg) => {
            assert!(
                msg.contains("output") && msg.contains("overflow"),
                "expected output element count overflow message, got: {msg}"
            );
        }
        other => panic!("expected RocmContractError::Shape for c_len overflow, got: {other:?}"),
    }
}

#[test]
fn rocm_contract_source_uses_checked_shape_products() {
    let source = include_str!("../src/rocm_contract.rs");
    let prod_code = source.split("#[cfg(test)]").next().unwrap_or(source);
    let normalized: String = prod_code.chars().filter(|c| !c.is_whitespace()).collect();
    for forbidden in ["iter().product", "product::<usize>", "s*=dims"] {
        assert!(
            !normalized.contains(forbidden),
            "src/rocm_contract.rs must not use unchecked `{forbidden}`"
        );
    }
}
