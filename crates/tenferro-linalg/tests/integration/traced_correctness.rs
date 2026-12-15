use num_complex::Complex64;
#[cfg(feature = "autodiff")]
use tenferro_linalg::EagerLinalgOps;
use tenferro_linalg::TracedLinalgOps;
use tenferro_linalg::{
    CholeskyOptions, Eig, Eigh, LinalgOps, Lu, MatOp, NormOptions, NormOrd, Qr, Slogdet, Svd,
    TriangularSolveOptions, Uplo,
};
use tenferro_runtime::{GraphCompiler, Tensor, TracedTensor, TypedTensor};
use tenferro_tensor::AxisVec;

use super::support;

fn f64_tensor(shape: Vec<usize>, data: Vec<f64>) -> Tensor {
    Tensor::from_typed::<f64>(TypedTensor::from_vec_col_major(shape, data).unwrap())
}

fn get_f64_data(tensor: &Tensor) -> &[f64] {
    tensor.as_slice::<f64>().unwrap()
}

fn get_c64_data(tensor: &Tensor) -> &[Complex64] {
    tensor.as_slice::<Complex64>().unwrap()
}

fn run_many(outputs: &[&TracedTensor]) -> Vec<Tensor> {
    let mut compiler = GraphCompiler::new();
    let program = compiler.compile(outputs, &[]).unwrap();
    support::run_all(&program, &[]).unwrap()
}

#[test]
fn traced_tensor_linalg_ext_exposes_svd() {
    let trace = tenferro_runtime::TraceContext::new();
    let a = trace
        .from_vec_col_major(vec![2, 2], vec![1.0_f64, 0.0, 0.0, 2.0])
        .unwrap();
    let Svd { u: _u, s, vh: _vt } = a.svd().unwrap();

    assert_eq!(s.rank(), 1);
}

#[test]
fn svd_traced_tensor_returns_three_outputs() {
    let trace = tenferro_runtime::TraceContext::new();
    let a = trace
        .from_tensor_concrete_shape(f64_tensor(vec![2, 2], vec![1.0, 0.0, 0.0, 2.0]))
        .unwrap();
    let Svd { u, s, vh: vt } = a.svd().unwrap();
    let results = run_many(&[&u, &s, &vt]);

    assert_eq!(results[0].shape(), &[2, 2]);
    assert_eq!(results[1].shape(), &[2]);
    assert_eq!(results[2].shape(), &[2, 2]);

    let mut singular_values = get_f64_data(&results[1]).to_vec();
    singular_values.sort_by(|lhs, rhs| lhs.partial_cmp(rhs).unwrap_or(std::cmp::Ordering::Equal));
    assert_eq!(singular_values, vec![1.0, 2.0]);
}

#[test]
fn qr_traced_tensor_returns_q_and_r() {
    let trace = tenferro_runtime::TraceContext::new();
    let a = trace
        .from_tensor_concrete_shape(f64_tensor(vec![2, 2], vec![1.0, 0.0, 0.0, 1.0]))
        .unwrap();
    let Qr { q, r } = a.qr().unwrap();
    let results = run_many(&[&q, &r]);

    assert_eq!(results[0].shape(), &[2, 2]);
    assert_eq!(results[1].shape(), &[2, 2]);
    assert_eq!(get_f64_data(&results[0]), &[1.0, 0.0, 0.0, 1.0]);
    assert_eq!(get_f64_data(&results[1]), &[1.0, 0.0, 0.0, 1.0]);
}

#[test]
fn eigh_traced_tensor_returns_values_and_vectors() {
    let trace = tenferro_runtime::TraceContext::new();
    let a = trace
        .from_tensor_concrete_shape(f64_tensor(vec![2, 2], vec![1.0, 0.0, 0.0, 3.0]))
        .unwrap();
    let Eigh { values, vectors } = a.eigh().unwrap();
    let results = run_many(&[&values, &vectors]);

    assert_eq!(results[0].shape(), &[2]);
    assert_eq!(results[1].shape(), &[2, 2]);

    let mut eigenvalues = get_f64_data(&results[0]).to_vec();
    eigenvalues.sort_by(|lhs, rhs| lhs.partial_cmp(rhs).unwrap_or(std::cmp::Ordering::Equal));
    assert_eq!(eigenvalues, vec![1.0, 3.0]);
}

#[test]
fn linalg_single_output_traced_tensor_functions_eval() {
    let trace = tenferro_runtime::TraceContext::new();
    let a = trace
        .from_tensor_concrete_shape(f64_tensor(vec![2, 2], vec![4.0, 0.0, 0.0, 9.0]))
        .unwrap();
    let b = trace
        .from_tensor_concrete_shape(f64_tensor(vec![2, 1], vec![8.0, 27.0]))
        .unwrap();

    let chol = a.cholesky().unwrap();
    let solved = a.solve(&b).unwrap();
    let triangular = a
        .triangular_solve_with(&b, &TriangularSolveOptions::default())
        .unwrap();
    let results = run_many(&[&chol, &solved, &triangular]);

    assert_eq!(get_f64_data(&results[0]), &[2.0, 0.0, 0.0, 3.0]);
    assert_eq!(get_f64_data(&results[1]), &[2.0, 3.0]);
    assert_eq!(get_f64_data(&results[2]), &[2.0, 3.0]);
}

#[test]
fn traced_cholesky_upper_uplo_returns_the_conjugate_transpose() {
    let trace = tenferro_runtime::TraceContext::new();
    let a = trace
        .from_tensor_concrete_shape(f64_tensor(vec![2, 2], vec![4.0, 2.0, 2.0, 3.0]))
        .unwrap();
    let lower = a
        .cholesky_with(&CholeskyOptions::default().uplo(Uplo::Lower))
        .unwrap();
    let upper = a
        .cholesky_with(&CholeskyOptions::default().uplo(Uplo::Upper))
        .unwrap();
    let results = run_many(&[&lower, &upper]);

    let l = get_f64_data(&results[0]);
    let u = get_f64_data(&results[1]);
    // u = l^H entry by entry, and `u` is upper triangular.
    for i in 0..2 {
        for j in 0..2 {
            assert!((u[i + 2 * j] - l[j + 2 * i]).abs() < 1e-12);
        }
    }
    assert_eq!(u[1], 0.0);
    assert!(u[0] > 0.0);
}

#[test]
fn traced_complex_triangular_solve_with_adjoint_matches_a_hand_checked_solution() {
    let trace = tenferro_runtime::TraceContext::new();
    // Lower triangular [[1 + i, 0], [2, 3 - i]], column-major.
    let a = trace
        .from_tensor_concrete_shape(Tensor::from_typed::<tenferro_tensor::Complex64>(
            TypedTensor::from_vec_col_major(
                vec![2, 2],
                vec![
                    Complex64::new(1.0, 1.0),
                    Complex64::new(2.0, 0.0),
                    Complex64::new(0.0, 0.0),
                    Complex64::new(3.0, -1.0),
                ],
            )
            .unwrap(),
        ))
        .unwrap();
    // With `x = [1 - 2i, 0.5 + 0.25i]`, `b = a^H x`.
    let x = [Complex64::new(1.0, -2.0), Complex64::new(0.5, 0.25)];
    let entries = [
        Complex64::new(1.0, 1.0),
        Complex64::new(2.0, 0.0),
        Complex64::new(0.0, 0.0),
        Complex64::new(3.0, -1.0),
    ];
    let mut b = [Complex64::new(0.0, 0.0); 2];
    for i in 0..2 {
        for k in 0..2 {
            b[i] += entries[k + 2 * i].conj() * x[k];
        }
    }
    let b = trace
        .from_tensor_concrete_shape(Tensor::from_typed::<tenferro_tensor::Complex64>(
            TypedTensor::from_vec_col_major(vec![2, 1], b.to_vec()).unwrap(),
        ))
        .unwrap();

    let solved = a
        .triangular_solve_with(&b, &TriangularSolveOptions::default().op(MatOp::Adjoint))
        .unwrap();
    let results = run_many(&[&solved]);

    let got = get_c64_data(&results[0]);
    for i in 0..2 {
        assert!((got[i] - x[i]).norm() < 1e-12);
    }
}

#[test]
fn traced_solve_accepts_a_tiny_nonzero_complex_pivot() {
    let trace = tenferro_runtime::TraceContext::new();
    // What: traced solve's LU-prepared lowering preserves a representable nonzero complex pivot.
    let scale = 2.0_f64.powi(-600);
    let a = trace
        .from_tensor_concrete_shape(Tensor::from_typed::<tenferro_tensor::Complex64>(
            TypedTensor::from_vec_col_major(vec![1, 1], vec![Complex64::new(scale, 0.0)]).unwrap(),
        ))
        .unwrap();
    let b = trace
        .from_tensor_concrete_shape(Tensor::from_typed::<tenferro_tensor::Complex64>(
            TypedTensor::from_vec_col_major(vec![1, 1], vec![Complex64::new(3.0 * scale, 0.0)])
                .unwrap(),
        ))
        .unwrap();

    let solved = a.solve(&b).unwrap();
    let results = run_many(&[&solved]);

    assert_eq!(get_c64_data(&results[0]), &[Complex64::new(3.0, 0.0)]);
}

#[test]
fn lu_traced_tensor_returns_four_outputs() {
    let trace = tenferro_runtime::TraceContext::new();
    let a = trace
        .from_tensor_concrete_shape(f64_tensor(vec![2, 2], vec![0.0, 1.0, 1.0, 0.0]))
        .unwrap();
    let Lu { p, l, u, parity } = a.lu().unwrap();
    let results = run_many(&[&p, &l, &u, &parity]);

    assert_eq!(results[0].shape(), &[2, 2]);
    assert_eq!(results[1].shape(), &[2, 2]);
    assert_eq!(results[2].shape(), &[2, 2]);
    assert_eq!(results[3].shape(), &[] as &[usize]);
    assert_eq!(get_f64_data(&results[3]), &[-1.0]);
}

#[test]
fn full_piv_lu_solve_traced_tensor_eval() {
    let trace = tenferro_runtime::TraceContext::new();
    let a = trace
        .from_tensor_concrete_shape(f64_tensor(vec![2, 2], vec![0.0, 2.0, 1.0, 3.0]))
        .unwrap();
    let b = trace
        .from_tensor_concrete_shape(f64_tensor(vec![2, 1], vec![-1.0, 5.0]))
        .unwrap();
    let x = a.full_piv_lu_solve(&b).unwrap();
    let results = run_many(&[&x]);

    assert_eq!(results[0].shape(), &[2, 1]);
    assert_eq!(get_f64_data(&results[0]), &[4.0, -1.0]);
}

#[test]
fn eig_traced_tensor_returns_complex_outputs() {
    let trace = tenferro_runtime::TraceContext::new();
    let a = trace
        .from_tensor_concrete_shape(f64_tensor(vec![2, 2], vec![1.0, 0.0, 0.0, 3.0]))
        .unwrap();
    let Eig { values, vectors } = a.eig().unwrap();
    let results = run_many(&[&values, &vectors]);

    assert_eq!(results[0].shape(), &[2]);
    assert_eq!(results[1].shape(), &[2, 2]);

    let mut eigenvalues = get_c64_data(&results[0]).to_vec();
    eigenvalues.sort_by(|lhs, rhs| {
        lhs.re
            .partial_cmp(&rhs.re)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    assert_eq!(eigenvalues[0], Complex64::new(1.0, 0.0));
    assert_eq!(eigenvalues[1], Complex64::new(3.0, 0.0));
}

#[test]
fn determinant_inverse_and_eigenvalue_helpers_eval() {
    let trace = tenferro_runtime::TraceContext::new();
    let a = trace
        .from_tensor_concrete_shape(f64_tensor(vec![2, 2], vec![2.0, 0.0, 0.0, 4.0]))
        .unwrap();

    let Slogdet {
        sign,
        log_abs_det: logabsdet,
    } = a.slogdet().unwrap();
    let determinant = a.det().unwrap();
    let inverse = a.inv().unwrap();
    let eigvals = a.eigvals().unwrap();
    let eigvalsh = a.eigvalsh().unwrap();
    let results = run_many(&[
        &sign,
        &logabsdet,
        &determinant,
        &inverse,
        &eigvals,
        &eigvalsh,
    ]);

    assert_eq!(get_f64_data(&results[0]), &[1.0]);
    assert_f64_eq(get_f64_data(&results[1])[0], (8.0f64).ln());
    assert_f64_eq(get_f64_data(&results[2])[0], 8.0);
    assert_tensor_f64_eq(get_f64_data(&results[3]), &[0.5, 0.0, 0.0, 0.25]);

    let mut general = get_c64_data(&results[4]).to_vec();
    general.sort_by(|lhs, rhs| {
        lhs.re
            .partial_cmp(&rhs.re)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    assert_eq!(general[0], Complex64::new(2.0, 0.0));
    assert_eq!(general[1], Complex64::new(4.0, 0.0));

    let mut hermitian = get_f64_data(&results[5]).to_vec();
    hermitian.sort_by(|lhs, rhs| lhs.partial_cmp(rhs).unwrap_or(std::cmp::Ordering::Equal));
    assert_eq!(hermitian, vec![2.0, 4.0]);
}

#[test]
fn pseudoinverse_and_norm_eval() {
    let trace = tenferro_runtime::TraceContext::new();
    let a = trace
        .from_tensor_concrete_shape(f64_tensor(vec![2, 2], vec![2.0, 0.0, 0.0, 4.0]))
        .unwrap();

    let pseudo_inverse = a.pinv().unwrap();
    let frob = a
        .norm_with(&NormOptions::default().axes(Some([0, 1].into_iter().collect::<AxisVec>())))
        .unwrap();
    let results = run_many(&[&pseudo_inverse, &frob]);

    assert_tensor_f64_eq(get_f64_data(&results[0]), &[0.5, 0.0, 0.0, 0.25]);
    assert_f64_eq(get_f64_data(&results[1])[0], (20.0f64).sqrt());
}

#[test]
fn traced_spectral_norm_preserves_signed_and_complex_input() {
    let trace = tenferro_runtime::TraceContext::new();
    let signed = trace
        .from_tensor_concrete_shape(f64_tensor(vec![2, 2], vec![1.0, 1.0, 1.0, -1.0]))
        .unwrap();
    let complex = trace
        .from_tensor_concrete_shape(Tensor::from_typed::<tenferro_tensor::Complex64>(
            TypedTensor::from_vec_col_major(
                vec![2, 2],
                vec![
                    Complex64::new(0.0, 1.0),
                    Complex64::new(0.0, 1.0),
                    Complex64::new(0.0, 1.0),
                    Complex64::new(0.0, -1.0),
                ],
            )
            .unwrap(),
        ))
        .unwrap();
    let outputs = [
        signed
            .norm_with(
                &NormOptions::default()
                    .ord(NormOrd::P(2.0))
                    .axes(Some([0, 1].into_iter().collect::<AxisVec>())),
            )
            .unwrap(),
        signed
            .norm_with(
                &NormOptions::default()
                    .ord(NormOrd::P(-2.0))
                    .axes(Some([0, 1].into_iter().collect::<AxisVec>())),
            )
            .unwrap(),
        complex
            .norm_with(
                &NormOptions::default()
                    .ord(NormOrd::P(2.0))
                    .axes(Some([0, 1].into_iter().collect::<AxisVec>())),
            )
            .unwrap(),
        complex
            .norm_with(
                &NormOptions::default()
                    .ord(NormOrd::P(-2.0))
                    .axes(Some([0, 1].into_iter().collect::<AxisVec>())),
            )
            .unwrap(),
    ];
    let output_refs = outputs.iter().collect::<Vec<_>>();
    let mut backend = tenferro_cpu::CpuEngine::serial();
    assert_eq!(backend.num_threads(), 1);
    let runtime = support::cpu_runtime_with_linalg(&backend).unwrap();
    let program = GraphCompiler::new().compile(&output_refs, &[]).unwrap();
    let results = support::run_program(&runtime, &mut backend, &program, &[]).unwrap();

    for result in results {
        assert!((get_f64_data(&result)[0] - 2.0_f64.sqrt()).abs() < 1.0e-12);
    }
}

#[test]
fn norm_supports_vector_zero_and_matrix_induced_orders() {
    let trace = tenferro_runtime::TraceContext::new();
    let vector = trace
        .from_tensor_concrete_shape(f64_tensor(vec![4], vec![1.0, 0.0, 2.0, -3.0]))
        .unwrap();
    let matrix = trace
        .from_tensor_concrete_shape(f64_tensor(vec![2, 2], vec![1.0, 3.0, 2.0, 4.0]))
        .unwrap();

    let zero_norm = vector
        .norm_with(
            &NormOptions::default()
                .ord(NormOrd::Zero)
                .axes(Some([0].into_iter().collect::<AxisVec>())),
        )
        .unwrap();
    let matrix_one = matrix
        .norm_with(
            &NormOptions::default()
                .ord(NormOrd::P(1.0))
                .axes(Some([0, 1].into_iter().collect::<AxisVec>())),
        )
        .unwrap();
    let matrix_neg_one = matrix
        .norm_with(
            &NormOptions::default()
                .ord(NormOrd::P(-1.0))
                .axes(Some([0, 1].into_iter().collect::<AxisVec>())),
        )
        .unwrap();
    let matrix_inf = matrix
        .norm_with(
            &NormOptions::default()
                .ord(NormOrd::Inf)
                .axes(Some([0, 1].into_iter().collect::<AxisVec>())),
        )
        .unwrap();
    let matrix_neg_inf = matrix
        .norm_with(
            &NormOptions::default()
                .ord(NormOrd::NegInf)
                .axes(Some([0, 1].into_iter().collect::<AxisVec>())),
        )
        .unwrap();
    let results = run_many(&[
        &zero_norm,
        &matrix_one,
        &matrix_neg_one,
        &matrix_inf,
        &matrix_neg_inf,
    ]);

    assert_f64_eq(get_f64_data(&results[0])[0], 3.0);
    assert_f64_eq(get_f64_data(&results[1])[0], 6.0);
    assert_f64_eq(get_f64_data(&results[2])[0], 4.0);
    assert_f64_eq(get_f64_data(&results[3])[0], 7.0);
    assert_f64_eq(get_f64_data(&results[4])[0], 3.0);
}

fn assert_f64_eq(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() < 1.0e-10,
        "expected {expected}, got {actual}"
    );
}

fn assert_tensor_f64_eq(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len(), "tensor length mismatch");
    for (&actual, &expected) in actual.iter().zip(expected.iter()) {
        assert_f64_eq(actual, expected);
    }
}

#[test]
fn zero_order_norm_counts_nan_entries_as_nonzero() {
    let trace = tenferro_runtime::TraceContext::new();
    // #2359: ord = 0 counts x != 0. abs(NaN) > 0 is false in IEEE 754, so the
    // former greater-than mask dropped NaN entries from the count. The traced
    // surface is the one where the complex case was untested, so the whole
    // boundary matrix is pinned here as on the concrete and eager surfaces.
    let real_cases: [(&str, Vec<f64>, f64); 5] = [
        ("nan_zero_two", vec![f64::NAN, 0.0, 2.0], 2.0),
        ("nan_one", vec![f64::NAN, 1.0], 2.0),
        ("signed_zeros_only", vec![-0.0, 0.0, -0.0], 0.0),
        (
            "both_infinities",
            vec![f64::INFINITY, f64::NEG_INFINITY, 0.0],
            2.0,
        ),
        ("inf_and_zero", vec![f64::INFINITY, 0.0], 1.0),
    ];
    for (_label, data, expected) in real_cases {
        let vector = trace
            .from_tensor_concrete_shape(f64_tensor(vec![data.len()], data))
            .unwrap();
        let count = vector
            .norm_with(
                &NormOptions::default()
                    .ord(NormOrd::Zero)
                    .axes(Some([0].into_iter().collect::<AxisVec>())),
            )
            .unwrap();
        assert_f64_eq(get_f64_data(&run_many(&[&count])[0])[0], expected);
    }

    let complex_cases: [(&str, Vec<Complex64>, f64); 4] = [
        (
            "real_nan",
            vec![
                Complex64::new(f64::NAN, 0.0),
                Complex64::new(0.0, 0.0),
                Complex64::new(0.0, 1.0),
            ],
            2.0,
        ),
        (
            "imag_nan",
            vec![Complex64::new(0.0, f64::NAN), Complex64::new(0.0, 0.0)],
            1.0,
        ),
        (
            "signed_zeros_only",
            vec![Complex64::new(-0.0, -0.0), Complex64::new(0.0, 0.0)],
            0.0,
        ),
        (
            "infinities",
            vec![
                Complex64::new(f64::INFINITY, 0.0),
                Complex64::new(f64::NEG_INFINITY, f64::NEG_INFINITY),
                Complex64::new(0.0, 0.0),
            ],
            2.0,
        ),
    ];
    for (_label, data, expected) in complex_cases {
        let vector = trace
            .from_tensor_concrete_shape(c64_tensor(vec![data.len()], data))
            .unwrap();
        let count = vector
            .norm_with(
                &NormOptions::default()
                    .ord(NormOrd::Zero)
                    .axes(Some([0].into_iter().collect::<AxisVec>())),
            )
            .unwrap();
        assert_f64_eq(get_f64_data(&run_many(&[&count])[0])[0], expected);
    }

    let matrix = trace
        .from_tensor_concrete_shape(f64_tensor(vec![2, 2], vec![f64::NAN, 0.0, 3.0, 0.0]))
        .unwrap();
    let complex_matrix = trace
        .from_tensor_concrete_shape(c64_tensor(
            vec![2, 2],
            vec![
                Complex64::new(f64::NAN, 0.0),
                Complex64::new(0.0, 0.0),
                Complex64::new(0.0, 0.0),
                Complex64::new(0.0, 1.0),
            ],
        ))
        .unwrap();

    let matrix_count = matrix
        .norm_with(
            &NormOptions::default()
                .ord(NormOrd::Zero)
                .axes(Some([0, 1].into_iter().collect::<AxisVec>())),
        )
        .unwrap();
    let complex_matrix_count = complex_matrix
        .norm_with(
            &NormOptions::default()
                .ord(NormOrd::Zero)
                .axes(Some([0, 1].into_iter().collect::<AxisVec>())),
        )
        .unwrap();
    let results = run_many(&[&matrix_count, &complex_matrix_count]);
    assert_f64_eq(get_f64_data(&results[0])[0], 2.0);
    assert_f64_eq(get_f64_data(&results[1])[0], 2.0);
}

fn c64_tensor(shape: Vec<usize>, data: Vec<Complex64>) -> Tensor {
    Tensor::from_typed::<Complex64>(TypedTensor::from_vec_col_major(shape, data).unwrap())
}

#[test]
fn traced_norm_over_an_empty_axis_is_a_real_zero() {
    let trace = tenferro_runtime::TraceContext::new();
    let a = trace
        .from_vec_col_major(vec![0, 2], Vec::<Complex64>::new())
        .unwrap();
    let norm = a
        .norm_with(&NormOptions::default().axes(Some([0].into_iter().collect::<AxisVec>())))
        .unwrap();
    let results = run_many(&[&norm]);

    assert_tensor_f64_eq(get_f64_data(&results[0]), &[0.0, 0.0]);
}

#[test]
fn traced_norm_over_no_axes_returns_the_elementwise_modulus() {
    let trace = tenferro_runtime::TraceContext::new();
    let real = trace
        .from_vec_col_major(vec![2, 2], vec![1.0_f64, -3.0, -4.0, 2.5])
        .unwrap();
    let complex = trace
        .from_vec_col_major(
            vec![2],
            vec![Complex64::new(3.0, -4.0), Complex64::new(0.0, 2.0)],
        )
        .unwrap();
    let real_norm = real
        .norm_with(&NormOptions::default().axes(Some([].into_iter().collect::<AxisVec>())))
        .unwrap();
    let complex_norm = complex
        .norm_with(&NormOptions::default().axes(Some([].into_iter().collect::<AxisVec>())))
        .unwrap();
    assert_eq!(real_norm.dtype(), tenferro_runtime::DType::F64);
    assert_eq!(complex_norm.dtype(), tenferro_runtime::DType::F64);

    let results = run_many(&[&real_norm, &complex_norm]);

    assert_eq!(results[0].shape(), &[2, 2]);
    assert_eq!(get_f64_data(&results[0]), &[1.0, 3.0, 4.0, 2.5]);
    assert_eq!(results[1].shape(), &[2]);
    assert_eq!(get_f64_data(&results[1]), &[5.0, 2.0]);
}

#[test]
fn traced_norm_extrema_over_an_empty_axis_refuse_like_the_concrete_surface() {
    // `Inf`/`NegInf` are extrema (`reduce_max`/`reduce_min`), which have no empty-fold
    // identity. The concrete, eager, and traced surfaces must all refuse a zero-length
    // reduced axis instead of folding the norm to 0 (#2846, #2923).
    let trace = tenferro_runtime::TraceContext::new();
    let concrete = Tensor::from_typed::<f64>(
        TypedTensor::from_vec_col_major(vec![0], Vec::<f64>::new()).unwrap(),
    );
    let mut engine = tenferro_cpu::CpuEngine::serial();
    #[cfg(feature = "autodiff")]
    let eager = tenferro_ad::EagerRuntime::new()
        .unwrap()
        .constant_from(Tensor::from_vec_col_major(vec![0], Vec::<f64>::new()).unwrap())
        .unwrap();
    for ord in [NormOrd::Inf, NormOrd::NegInf] {
        let options = || {
            NormOptions::default()
                .ord(ord)
                .axes(Some([0].into_iter().collect::<AxisVec>()))
        };
        let a = trace
            .from_vec_col_major(vec![0], Vec::<f64>::new())
            .unwrap();
        let norm = a
            .norm_with(&options())
            .expect("the traced surface defers the fold to the reduction");
        let mut compiler = GraphCompiler::new();
        let program = compiler.compile(&[&norm], &[]).unwrap();
        let error = support::run_all(&program, &[])
            .expect_err("an extrema fold has no empty-fold identity");
        let concrete_error = concrete
            .norm_with(&options(), &mut engine)
            .expect_err("the concrete surface refuses the same input");
        // All three surfaces must report the same validation kind, not just some error.
        let expected_kind = tenferro_tensor::ErrorKind::Validation(
            tenferro_tensor::ValidationKind::InvalidArgument,
        );
        assert_eq!(error.kind(), expected_kind);
        assert_eq!(concrete_error.kind(), expected_kind);
        #[cfg(feature = "autodiff")]
        let eager_error = eager
            .runtime()
            .with_eager_session(&mut engine, |session| session.norm_with(&eager, &options()))
            .expect_err("the eager surface refuses the same input");
        #[cfg(feature = "autodiff")]
        assert_eq!(eager_error.kind(), expected_kind);
        #[cfg(feature = "autodiff")]
        let messages = vec![
            error.to_string(),
            concrete_error.to_string(),
            eager_error.to_string(),
        ];
        #[cfg(not(feature = "autodiff"))]
        let messages = vec![error.to_string(), concrete_error.to_string()];
        for message in messages {
            assert!(
                message.contains("cannot reduce over zero-length axis 0"),
                "unexpected error: {message}"
            );
        }
    }
}

#[test]
fn traced_pinv_rtol_and_p_norm_use_their_scalars() {
    let trace = tenferro_runtime::TraceContext::new();
    let a = trace
        .from_tensor_concrete_shape(f64_tensor(vec![2, 2], vec![2.0, 0.0, 0.0, 0.5]))
        .unwrap();
    // The threshold is `rtol * max(s)` = 1, so 0.5 is dropped and 2 is inverted.
    let inverse = a
        .pinv_with(&tenferro_linalg::PinvOptions::default().rtol(Some(0.5)))
        .unwrap();
    // Columns `[1, 1]` and `[2, 0]`: two nonzeros, so swapping `p` and `1/p` gives 8, not 2^(1/3).
    let b = trace
        .from_tensor_concrete_shape(f64_tensor(vec![2, 2], vec![1.0, 1.0, 2.0, 0.0]))
        .unwrap();
    let p_norm = b
        .norm_with(
            &NormOptions::default()
                .ord(NormOrd::P(3.0))
                .axes(Some([0].into_iter().collect::<AxisVec>())),
        )
        .unwrap();
    let results = run_many(&[&inverse, &p_norm]);

    assert_tensor_f64_eq(get_f64_data(&results[0]), &[0.5, 0.0, 0.0, 0.0]);
    assert_tensor_f64_eq(get_f64_data(&results[1]), &[2.0_f64.cbrt(), 2.0]);
}
