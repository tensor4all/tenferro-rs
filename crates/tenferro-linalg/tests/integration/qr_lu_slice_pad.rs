//! Wide QR and rectangular LU / FullPivLu JVP & VJP numerical verification
//! (central finite differences + JVP/VJP adjoint identity) and structural
//! `Slice`/`Pad`/`Concatenate` plan census (confirming zero indicator-matrix
//! `DotGeneral` ops).

use num_complex::Complex64;
use tenferro_ad::AdContext;
use tenferro_cpu::CpuEngine;
use tenferro_linalg::{FullPivLu, Lu, Qr, QrGauge, QrOptions, TracedLinalgOps};
use tenferro_runtime::program::{CoreSemanticOp, SemanticOpRef};
use tenferro_runtime::{
    CompiledGraph, DimExpr, ExecutionEngine, GraphCompiler, Runtime, TraceContext, TracedTensor,
};
use tenferro_tensor::{DType, Tensor, TensorRead};

fn ad_context() -> AdContext {
    AdContext::builder()
        .with_semantic_extension_rules(tenferro_linalg::semantic_ad_rules().unwrap())
        .unwrap()
        .build()
        .unwrap()
}

fn cpu_runtime(engine: &CpuEngine) -> Runtime {
    let mut builder = Runtime::builder();
    builder
        .register_engine(tenferro_cpu::runtime_engine_registration(engine).unwrap())
        .unwrap();
    builder
        .install_extension_module(
            tenferro_linalg::extension_module::<CpuEngine>(
                tenferro_cpu::runtime_engine_id().unwrap(),
            )
            .unwrap(),
        )
        .unwrap();
    builder.build().unwrap()
}

fn eval_with_inputs(
    output: &TracedTensor,
    placeholders: &[&TracedTensor],
    concrete_inputs: &[&Tensor],
) -> Tensor {
    eval_with_graph(output, placeholders, concrete_inputs).0
}

fn eval_with_graph(
    output: &TracedTensor,
    placeholders: &[&TracedTensor],
    concrete_inputs: &[&Tensor],
) -> (Tensor, CompiledGraph) {
    let mut engine = CpuEngine::serial();
    let runtime = cpu_runtime(&engine);
    let compiled = GraphCompiler::new()
        .compile(&[output], placeholders)
        .unwrap();
    let reads: Vec<TensorRead<'_>> = concrete_inputs
        .iter()
        .map(|tensor| TensorRead::from_tensor(tensor))
        .collect();
    let prepared = runtime
        .prepare(&compiled, &reads, &[engine.target()])
        .unwrap();
    let mut outputs = {
        let mut engines: [&mut dyn ExecutionEngine; 1] = [&mut engine];
        runtime.run(&mut engines, &prepared, &reads).unwrap()
    };
    (
        outputs.remove(0).into_tensor(&mut engine).unwrap(),
        compiled,
    )
}

fn make_matrix(shape: &[usize], complex: bool, seed: f64) -> Tensor {
    let m = shape[0];
    let n = shape[1];
    let batch: usize = shape[2..].iter().product();
    let total = m * n * batch;
    if complex {
        let mut data = Vec::with_capacity(total);
        for b in 0..batch {
            for col in 0..n {
                for row in 0..m {
                    let k = (row + 1) as f64 * 0.41
                        + (col + 1) as f64 * 0.73
                        + (b + 1) as f64 * 1.19
                        + seed;
                    let diag = if row == col {
                        3.2 + 0.5 * row as f64
                    } else {
                        0.0
                    };
                    data.push(Complex64::new(diag + 0.35 * k.sin(), 0.25 * k.cos()));
                }
            }
        }
        Tensor::from_vec_col_major(shape.to_vec(), data).unwrap()
    } else {
        let mut data = Vec::with_capacity(total);
        for b in 0..batch {
            for col in 0..n {
                for row in 0..m {
                    let k = (row + 1) as f64 * 0.41
                        + (col + 1) as f64 * 0.73
                        + (b + 1) as f64 * 1.19
                        + seed;
                    let diag = if row == col {
                        3.2 + 0.5 * row as f64
                    } else {
                        0.0
                    };
                    data.push(diag + 0.35 * k.sin());
                }
            }
        }
        Tensor::from_vec_col_major(shape.to_vec(), data).unwrap()
    }
}

fn make_tangent(shape: &[usize], complex: bool, seed: f64) -> Tensor {
    let total: usize = shape.iter().product();
    if complex {
        let data: Vec<_> = (0..total)
            .map(|i| {
                let x = (i + 1) as f64 * 0.53 + seed;
                Complex64::new(0.2 * x.cos(), -0.15 * x.sin())
            })
            .collect();
        Tensor::from_vec_col_major(shape.to_vec(), data).unwrap()
    } else {
        let data: Vec<_> = (0..total)
            .map(|i| 0.2 * ((i + 1) as f64 * 0.53 + seed).cos())
            .collect();
        Tensor::from_vec_col_major(shape.to_vec(), data).unwrap()
    }
}

fn add_scaled(base: &Tensor, dir: &Tensor, scale: f64) -> Tensor {
    let shape = base.shape().to_vec();
    match base.dtype() {
        DType::F64 => {
            let data: Vec<f64> = base
                .as_slice::<f64>()
                .unwrap()
                .iter()
                .zip(dir.as_slice::<f64>().unwrap())
                .map(|(&a, &d)| a + scale * d)
                .collect();
            Tensor::from_vec_col_major(shape, data).unwrap()
        }
        DType::C64 => {
            let data: Vec<Complex64> = base
                .as_slice::<Complex64>()
                .unwrap()
                .iter()
                .zip(dir.as_slice::<Complex64>().unwrap())
                .map(|(&a, &d)| a + Complex64::new(scale, 0.0) * d)
                .collect();
            Tensor::from_vec_col_major(shape, data).unwrap()
        }
        other => panic!("unexpected dtype {other:?} in add_scaled helper"),
    }
}

fn real_inner_product(a: &Tensor, b: &Tensor) -> f64 {
    match a.dtype() {
        DType::F64 => a
            .as_slice::<f64>()
            .unwrap()
            .iter()
            .zip(b.as_slice::<f64>().unwrap())
            .map(|(&x, &y)| x * y)
            .sum(),
        DType::C64 => a
            .as_slice::<Complex64>()
            .unwrap()
            .iter()
            .zip(b.as_slice::<Complex64>().unwrap())
            .map(|(&x, &y)| (x.conj() * y).re)
            .sum(),
        other => panic!("unexpected dtype {other:?} in real_inner_product helper"),
    }
}

fn traced_from_host(trace: &TraceContext, tensor: &Tensor) -> TracedTensor {
    let shape = tensor.shape().to_vec();
    match tensor.dtype() {
        DType::F64 => trace
            .from_vec_col_major(shape, tensor.as_slice::<f64>().unwrap().to_vec())
            .unwrap(),
        DType::C64 => trace
            .from_vec_col_major(shape, tensor.as_slice::<Complex64>().unwrap().to_vec())
            .unwrap(),
        other => panic!("unexpected dtype {other:?} in traced_from_host helper"),
    }
}

fn real_weighted_loss(value: &TracedTensor, weight_seed: f64, rank: usize) -> TracedTensor {
    let axes: Vec<isize> = (0..rank).map(|a| a as isize).collect();
    // Use `sum(v * v)` (plus `sum(v)` when `weight_seed > 0.0`, and `z + conj(z)`
    // for complex values) so the loss depends on every entry non-trivially
    // without requiring a concrete shape for symbolic tests.
    let sq = value.mul(value).unwrap();
    let summed = sq.reduce_sum(Some(&axes)).unwrap();
    let shifted = if weight_seed > 0.0 {
        let lin = value.reduce_sum(Some(&axes)).unwrap();
        summed.add(&lin).unwrap()
    } else {
        summed
    };
    if value.dtype() == DType::C64 {
        let conj = shifted.conj().unwrap();
        shifted.add(&conj).unwrap().cast(DType::F64).unwrap()
    } else {
        shifted
    }
}

fn scalar_f64(tensor: &Tensor) -> f64 {
    tensor.as_slice::<f64>().unwrap()[0]
}

fn verify_jvp_vjp_and_fd(
    label: &str,
    shape: &[usize],
    complex: bool,
    symbolic: bool,
    loss_fn: impl Fn(&TracedTensor) -> TracedTensor,
) -> (CompiledGraph, CompiledGraph) {
    let ad = ad_context();
    let trace = TraceContext::new();
    let a_val = make_matrix(shape, complex, 0.3);
    let da_val = make_tangent(shape, complex, 1.7);
    let dtype = if complex { DType::C64 } else { DType::F64 };

    let (x, dx, placeholders, inputs_for_vjp, inputs_for_jvp): (
        TracedTensor,
        TracedTensor,
        Vec<TracedTensor>,
        Vec<&Tensor>,
        Vec<&Tensor>,
    ) = if symbolic {
        let x = trace.input_symbolic_shape(dtype, shape.len()).unwrap();
        let dx = trace.input_symbolic_shape(dtype, shape.len()).unwrap();
        (
            x.clone(),
            dx.clone(),
            vec![x, dx],
            vec![&a_val],
            vec![&a_val, &da_val],
        )
    } else {
        let x = traced_from_host(&trace, &a_val);
        let dx = traced_from_host(&trace, &da_val);
        (x, dx, vec![], vec![], vec![])
    };

    let loss = loss_fn(&x);
    let grad = ad.grad(&loss, &x).unwrap();
    let jvp = ad.jvp(&loss, &x, &dx).unwrap();

    let (grad_val, vjp_graph) = if symbolic {
        eval_with_graph(&grad, &[&placeholders[0]], &inputs_for_vjp)
    } else {
        eval_with_graph(&grad, &[], &[])
    };
    let (jvp_val, jvp_graph) = if symbolic {
        eval_with_graph(&jvp, &[&placeholders[0], &placeholders[1]], &inputs_for_jvp)
    } else {
        eval_with_graph(&jvp, &[], &[])
    };

    let directional_jvp = scalar_f64(&jvp_val);
    let directional_vjp = real_inner_product(&grad_val, &da_val);

    // 1. Exact JVP-VJP adjoint identity (<grad, da> == JVP(da)).
    let adjoint_err = (directional_jvp - directional_vjp).abs();
    assert!(
        adjoint_err < 1e-12,
        "{label}: JVP vs VJP directional derivative mismatch \
         jvp={directional_jvp:.16e}, vjp={directional_vjp:.16e}, err={adjoint_err:e}"
    );

    // 2. Central finite difference check (h = 1e-6).
    let h = 1e-6;
    let a_plus = add_scaled(&a_val, &da_val, h);
    let a_minus = add_scaled(&a_val, &da_val, -h);
    let eval_loss = |mat: &Tensor| {
        let t = TraceContext::new();
        let x_m = traced_from_host(&t, mat);
        let l_m = loss_fn(&x_m);
        scalar_f64(&eval_with_inputs(&l_m, &[], &[]))
    };
    let fd = (eval_loss(&a_plus) - eval_loss(&a_minus)) / (2.0 * h);
    let fd_err = (directional_vjp - fd).abs();
    let tol = 1e-7 * (1.0 + fd.abs());
    assert!(
        fd_err < tol,
        "{label}: VJP vs central FD mismatch vjp={directional_vjp:.12e}, fd={fd:.12e}, err={fd_err:e}"
    );
    (jvp_graph, vjp_graph)
}

#[test]
fn wide_qr_jvp_and_vjp_match_central_fd_concrete_batched_and_symbolic() {
    let qr_opts = QrOptions::default().gauge(QrGauge::PositiveDiagonal);
    for complex in [false, true] {
        // Concrete wide 2D, batched wide 3D, tall 2D, square 2D, and symbolic wide 2D/3D.
        for (tag, shape, symbolic) in [
            ("wide_2d_concrete", vec![3, 5], false),
            ("wide_3d_batched", vec![3, 5, 2], false),
            ("tall_2d_concrete", vec![5, 3], false),
            ("square_2d_concrete", vec![3, 3], false),
            ("wide_2d_symbolic", vec![3, 5], true),
            ("wide_3d_symbolic", vec![3, 5, 2], true),
        ] {
            let rank = shape.len();
            // Combined Q + R loss
            verify_jvp_vjp_and_fd(
                &format!("qr_q_and_r_{tag}_complex={complex}"),
                &shape,
                complex,
                symbolic,
                |x| {
                    let Qr { q, r } = x.qr_with(&qr_opts).unwrap();
                    real_weighted_loss(&q, 1.0, rank)
                        .add(&real_weighted_loss(&r, 1.0, rank))
                        .unwrap()
                },
            );
            // Q-only loss
            verify_jvp_vjp_and_fd(
                &format!("qr_q_only_{tag}_complex={complex}"),
                &shape,
                complex,
                symbolic,
                |x| {
                    let Qr { q, .. } = x.qr_with(&qr_opts).unwrap();
                    real_weighted_loss(&q, 1.0, rank)
                },
            );
            // R-only loss
            verify_jvp_vjp_and_fd(
                &format!("qr_r_only_{tag}_complex={complex}"),
                &shape,
                complex,
                symbolic,
                |x| {
                    let Qr { r, .. } = x.qr_with(&qr_opts).unwrap();
                    real_weighted_loss(&r, 1.0, rank)
                },
            );
        }
    }
}

#[test]
fn rectangular_lu_and_full_piv_lu_jvp_and_vjp_match_central_fd() {
    for complex in [false, true] {
        for (tag, shape, symbolic) in [
            ("tall_2d_concrete", vec![5, 3], false),
            ("wide_2d_concrete", vec![3, 5], false),
            ("tall_3d_batched", vec![4, 3, 2], false),
            ("wide_3d_batched", vec![3, 4, 2], false),
            ("tall_2d_symbolic", vec![5, 3], true),
            ("wide_2d_symbolic", vec![3, 5], true),
        ] {
            let rank = shape.len();
            verify_jvp_vjp_and_fd(
                &format!("lu_{tag}_complex={complex}"),
                &shape,
                complex,
                symbolic,
                |x| {
                    let Lu { l, u, .. } = x.lu().unwrap();
                    real_weighted_loss(&l, 1.0, rank)
                        .add(&real_weighted_loss(&u, 1.0, rank))
                        .unwrap()
                },
            );
            if !symbolic && rank == 2 {
                verify_jvp_vjp_and_fd(
                    &format!("full_piv_lu_{tag}_complex={complex}"),
                    &shape,
                    complex,
                    false,
                    |x| {
                        let FullPivLu { l, u, .. } = x.full_piv_lu().unwrap();
                        real_weighted_loss(&l, 1.0, rank)
                            .add(&real_weighted_loss(&u, 1.0, rank))
                            .unwrap()
                    },
                );
            }
        }
    }
}

#[test]
fn zero_column_lu_preserves_row_permutations_and_empty_tangents() {
    let trace = TraceContext::new();
    let ad = ad_context();
    let shape = [2, 0, 2];
    let x = trace.from_vec_col_major(shape, Vec::<f64>::new()).unwrap();
    let dx = trace.from_vec_col_major(shape, Vec::<f64>::new()).unwrap();
    let Lu { p, u, parity, .. } = x.lu().unwrap();

    let permutation = eval_with_inputs(&p, &[], &[]);
    assert_eq!(permutation.shape(), &[2, 2, 2]);
    assert_eq!(
        permutation.as_slice::<f64>().unwrap(),
        &[1., 0., 0., 1., 1., 0., 0., 1.]
    );
    let signs = eval_with_inputs(&parity, &[], &[]);
    assert_eq!(signs.as_slice::<f64>().unwrap(), &[1., 1.]);

    let loss = u.reduce_sum(None).unwrap();
    let grad = ad.grad(&loss, &x).unwrap();
    let jvp = ad.jvp(&loss, &x, &dx).unwrap();
    assert_eq!(eval_with_inputs(&grad, &[], &[]).shape(), shape);
    assert_eq!(scalar_f64(&eval_with_inputs(&jvp, &[], &[])), 0.0);
}

#[derive(Default)]
struct OpCensus {
    dot_general: usize,
    slice: usize,
    pad: usize,
    concatenate: usize,
}

fn count_core_ops(tensor: &TracedTensor) -> OpCensus {
    let compiled = GraphCompiler::new().compile(&[tensor], &[]).unwrap();
    census(&compiled)
}

fn census(graph: &CompiledGraph) -> OpCensus {
    let mut census = OpCensus::default();
    for op in graph.program().operations() {
        match op.op() {
            SemanticOpRef::Core(CoreSemanticOp::DotGeneral { .. }) => census.dot_general += 1,
            SemanticOpRef::Core(CoreSemanticOp::Slice(_)) => census.slice += 1,
            SemanticOpRef::Core(CoreSemanticOp::Pad(_)) => census.pad += 1,
            SemanticOpRef::Core(CoreSemanticOp::Concatenate { .. }) => census.concatenate += 1,
            _ => {}
        }
    }
    census
}

#[test]
fn wide_householder_qr_q_columns_slices_the_tangent_and_matches_fd() {
    let loss = |a: &TracedTensor| {
        let q = a
            .householder_qr()
            .unwrap()
            .q_columns(1..3, QrOptions::default().gauge(QrGauge::PositiveDiagonal))
            .unwrap();
        real_weighted_loss(&q, 1.0, 2)
    };
    let (jvp, vjp) = verify_jvp_vjp_and_fd("wide_q_columns", &[3, 5], false, false, loss);
    let (jvp, vjp) = (census(&jvp), census(&vjp));
    // Only Q^H @ dx_rinv and Q @ dr_leading_hat need products. Slice
    // the leading dA and R blocks, then select the requested dQ columns.
    assert_eq!((jvp.dot_general, jvp.slice), (2, 3));
    assert_eq!((vjp.dot_general, vjp.pad), (2, 2));
}

#[test]
fn wide_qr_symbolic_batch_uses_leading_column_selector_and_matches_fd() {
    let loss = |input: &TracedTensor| {
        let a = input
            .reshape_sym(&[3.into(), 5.into(), input.sym_size(2).unwrap()])
            .unwrap();
        let q = a
            .qr_with(&QrOptions::default().gauge(QrGauge::PositiveDiagonal))
            .unwrap()
            .q;
        real_weighted_loss(&q, 1.0, 3)
    };
    let (jvp, vjp) = verify_jvp_vjp_and_fd("wide_qr_symbolic_batch", &[3, 5, 2], false, true, loss);
    // The selector [I | 0] is applied to both dA and R.
    for graph in [&jvp, &vjp] {
        let mixed_selector = graph.program().operations().any(|op| {
            let SemanticOpRef::Core(CoreSemanticOp::BroadcastInDim { shape, .. }) = op.op() else {
                return false;
            };
            matches!(shape.as_slice(), [m, n, DimExpr::InputDim { axis: 2, .. }]
                if m.eval(&[]) == Ok(3) && n.eval(&[]) == Ok(2))
        });
        assert!(
            mixed_selector,
            "selector must broadcast its zero block to [3, 2, B]"
        );
        let census = census(graph);
        assert_eq!((census.dot_general, census.concatenate), (4, 1));
        assert_eq!((census.slice, census.pad), (0, 0));
    }
}

#[test]
fn wide_qr_and_rectangular_lu_emit_zero_indicator_matrix_dot_general_ops() {
    let ad = ad_context();

    // Wide QR (m=3, n=5) and batched wide QR (m=3, n=5, b=2):
    // True mathematical DotGeneral count is 5 (qh@dx_rinv, q@dr_leading_hat,
    // dr_leading_hat@r_leading, qh@da_trailing, omega@r_trailing) — ZERO
    // indicator-matrix GEMMs (was 11 before Slice/Concatenate replacement).
    for shape in [vec![3, 5], vec![3, 5, 2]] {
        let trace = TraceContext::new();
        let a = traced_from_host(&trace, &make_matrix(&shape, false, 0.2));
        let da = traced_from_host(&trace, &make_tangent(&shape, false, 0.9));
        let rank = shape.len();
        let Qr { q, r } = a.qr().unwrap();
        let loss = real_weighted_loss(&q, 0.0, rank)
            .add(&real_weighted_loss(&r, 0.0, rank))
            .unwrap();

        let jvp = ad.jvp(&loss, &a, &da).unwrap();
        let jvp_census = count_core_ops(&jvp);
        assert_eq!(
            jvp_census.dot_general, 5,
            "wide QR {shape:?} JVP must emit only the 5 mathematical DotGeneral ops (zero indicator GEMMs)"
        );
        assert!(
            jvp_census.slice >= 4 && jvp_census.concatenate >= 1,
            "wide QR {shape:?} JVP must use Slice and Concatenate (got slice={}, concat={})",
            jvp_census.slice,
            jvp_census.concatenate
        );

        let grad = ad.grad(&loss, &a).unwrap();
        let vjp_census = count_core_ops(&grad);
        assert_eq!(
            vjp_census.dot_general, 5,
            "wide QR {shape:?} VJP must emit only the 5 mathematical DotGeneral ops (zero indicator GEMMs)"
        );
        assert!(
            vjp_census.slice >= 4 && vjp_census.pad >= 2,
            "wide QR {shape:?} VJP must transpose Concatenate via Slice and Slice via Pad (got slice={}, pad={})",
            vjp_census.slice,
            vjp_census.pad
        );
    }

    // Rectangular LU (tall 5x3 and wide 3x5):
    // True mathematical DotGeneral count is 3 (P@dA, L_sq@X_lower, X_upper@U_sq) —
    // ZERO indicator-matrix GEMMs (was 4 before Slice/Pad replacement).
    for shape in [vec![5, 3], vec![3, 5]] {
        let trace = TraceContext::new();
        let a = traced_from_host(&trace, &make_matrix(&shape, false, 0.4));
        let da = traced_from_host(&trace, &make_tangent(&shape, false, 1.1));
        let Lu { l, u, .. } = a.lu().unwrap();
        let loss = real_weighted_loss(&l, 0.0, 2)
            .add(&real_weighted_loss(&u, 0.0, 2))
            .unwrap();

        let jvp = ad.jvp(&loss, &a, &da).unwrap();
        let jvp_census = count_core_ops(&jvp);
        assert_eq!(
            jvp_census.dot_general, 3,
            "rectangular LU {shape:?} JVP must emit only the 3 mathematical DotGeneral ops (zero indicator GEMMs)"
        );
        assert!(
            jvp_census.slice >= 1,
            "rectangular LU {shape:?} JVP must slice the factor tangent instead of multiplying by an indicator matrix"
        );

        let grad = ad.grad(&loss, &a).unwrap();
        let vjp_census = count_core_ops(&grad);
        assert_eq!(
            vjp_census.dot_general, 3,
            "rectangular LU {shape:?} VJP must emit only the 3 mathematical DotGeneral ops (zero indicator GEMMs)"
        );
        assert!(
            vjp_census.pad >= 1,
            "rectangular LU {shape:?} VJP must pad the factor cotangent instead of multiplying by an indicator matrix"
        );
    }
}
