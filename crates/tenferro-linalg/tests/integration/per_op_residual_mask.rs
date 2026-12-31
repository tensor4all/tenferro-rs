//! Eager vs traced backward parity across per-op residual masks (`F64` & `C64`,
//! tall/square/wide and batched).

use num_complex::Complex64;
use std::sync::Arc;
use tenferro_ad::{AdContext, EagerRuntime, EagerTensor};
use tenferro_cpu::CpuEngine;
use tenferro_linalg::{
    EagerLinalgOps, Eig, Eigh, FullPivLu, Lu, Qr, Slogdet, Svd, TracedLinalgOps,
    TriangularSolveOptions,
};
use tenferro_runtime::{ExecutionEngine, Runtime, TraceContext, TracedTensor};
use tenferro_tensor::{DType, Tensor, TensorRead};

fn build_ad_and_eager() -> (AdContext, Arc<EagerRuntime>) {
    let ad = AdContext::builder()
        .with_semantic_extension_rules(tenferro_linalg::semantic_ad_rules().unwrap())
        .unwrap()
        .build()
        .unwrap();
    let eager = EagerRuntime::with_ad_context(&ad).unwrap();
    (ad, eager)
}

fn build_cpu_runtime(engine: &CpuEngine) -> Runtime {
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

fn eval_traced(tensor: &TracedTensor) -> Tensor {
    let mut engine = CpuEngine::serial();
    let runtime = build_cpu_runtime(&engine);
    let compiled = tenferro_runtime::GraphCompiler::new()
        .compile(&[tensor], &[])
        .unwrap();
    let reads: Vec<TensorRead<'_>> = Vec::new();
    let prepared = runtime
        .prepare(&compiled, &reads, &[engine.target()])
        .unwrap();
    let mut outputs = {
        let mut engines: [&mut dyn ExecutionEngine; 1] = [&mut engine];
        runtime.run(&mut engines, &prepared, &reads).unwrap()
    };
    outputs.remove(0).into_tensor(&mut engine).unwrap()
}

fn make_general_matrix(shape: &[usize], complex: bool, seed: f64) -> Tensor {
    let m = shape[0];
    let n = shape[1];
    let batch: usize = shape[2..].iter().product();
    let total = m * n * batch;
    if complex {
        let mut data = Vec::with_capacity(total);
        for b in 0..batch {
            for col in 0..n {
                for row in 0..m {
                    let k = (row + 1) as f64 * 0.37
                        + (col + 1) as f64 * 0.71
                        + (b + 1) as f64 * 1.13
                        + seed;
                    let diag = if row == col {
                        3.5 + 0.4 * row as f64
                    } else {
                        0.0
                    };
                    data.push(Complex64::new(diag + 0.3 * k.sin(), 0.25 * k.cos()));
                }
            }
        }
        Tensor::from_vec_col_major(shape.to_vec(), data).unwrap()
    } else {
        let mut data = Vec::with_capacity(total);
        for b in 0..batch {
            for col in 0..n {
                for row in 0..m {
                    let k = (row + 1) as f64 * 0.37
                        + (col + 1) as f64 * 0.71
                        + (b + 1) as f64 * 1.13
                        + seed;
                    let diag = if row == col {
                        3.5 + 0.4 * row as f64
                    } else {
                        0.0
                    };
                    data.push(diag + 0.3 * k.sin());
                }
            }
        }
        Tensor::from_vec_col_major(shape.to_vec(), data).unwrap()
    }
}

fn make_spd_matrix(shape: &[usize], complex: bool, seed: f64) -> Tensor {
    let n = shape[0];
    assert_eq!(n, shape[1], "SPD helper requires square matrices");
    let batch: usize = shape[2..].iter().product();
    let total = n * n * batch;
    if complex {
        let mut data = vec![Complex64::new(0.0, 0.0); total];
        for b in 0..batch {
            for col in 0..n {
                for row in 0..n {
                    let idx = row + col * n + b * n * n;
                    if row == col {
                        data[idx] = Complex64::new(4.5 + 0.6 * row as f64 + 0.2 * b as f64, 0.0);
                    } else if row > col {
                        let k = (row + 1) as f64 * 0.43
                            + (col + 1) as f64 * 0.89
                            + (b + 1) as f64 * 0.51
                            + seed;
                        let val = Complex64::new(0.2 * k.sin(), 0.15 * k.cos());
                        data[idx] = val;
                        data[col + row * n + b * n * n] = val.conj();
                    }
                }
            }
        }
        Tensor::from_vec_col_major(shape.to_vec(), data).unwrap()
    } else {
        let mut data = vec![0.0_f64; total];
        for b in 0..batch {
            for col in 0..n {
                for row in 0..n {
                    let idx = row + col * n + b * n * n;
                    if row == col {
                        data[idx] = 4.5 + 0.6 * row as f64 + 0.2 * b as f64;
                    } else if row > col {
                        let k = (row + 1) as f64 * 0.43
                            + (col + 1) as f64 * 0.89
                            + (b + 1) as f64 * 0.51
                            + seed;
                        let val = 0.2 * k.sin();
                        data[idx] = val;
                        data[col + row * n + b * n * n] = val;
                    }
                }
            }
        }
        Tensor::from_vec_col_major(shape.to_vec(), data).unwrap()
    }
}

fn clone_host_tensor(tensor: &Tensor) -> Tensor {
    let shape = tensor.shape().to_vec();
    match tensor.dtype() {
        DType::F64 => {
            Tensor::from_vec_col_major(shape, tensor.as_slice::<f64>().unwrap().to_vec()).unwrap()
        }
        DType::C64 => {
            Tensor::from_vec_col_major(shape, tensor.as_slice::<Complex64>().unwrap().to_vec())
                .unwrap()
        }
        other => panic!("unexpected dtype {other:?} in host tensor clone helper"),
    }
}

fn to_complex_vec(tensor: &Tensor) -> Vec<Complex64> {
    match tensor.dtype() {
        DType::F64 => tensor
            .as_slice::<f64>()
            .unwrap()
            .iter()
            .map(|&x| Complex64::new(x, 0.0))
            .collect(),
        DType::C64 => tensor.as_slice::<Complex64>().unwrap().to_vec(),
        other => panic!("unexpected dtype {other:?} in parity check"),
    }
}

fn assert_tensors_close(label: &str, eager: &EagerTensor, traced: &Tensor, tol: f64) {
    let eager_val = eager.value().unwrap();
    assert_eq!(
        eager_val.shape(),
        traced.shape(),
        "{label}: shape mismatch between eager and traced gradients"
    );
    assert_eq!(
        eager_val.dtype(),
        traced.dtype(),
        "{label}: dtype mismatch between eager and traced gradients"
    );
    let e: Vec<Complex64> = match eager_val.dtype() {
        DType::F64 => eager_val
            .as_slice::<f64>()
            .unwrap()
            .iter()
            .map(|&x| Complex64::new(x, 0.0))
            .collect(),
        DType::C64 => eager_val.as_slice::<Complex64>().unwrap().to_vec(),
        other => panic!("unexpected eager dtype {other:?} in parity check"),
    };
    let t = to_complex_vec(traced);
    let max_err = e
        .iter()
        .zip(&t)
        .enumerate()
        .map(|(i, (a, b))| {
            let error = (a - b).norm();
            assert!(
                error.is_finite(),
                "{label}: gradient[{i}] eager={a}, traced={b}"
            );
            error
        })
        .fold(0.0_f64, f64::max);
    assert!(
        max_err < tol,
        "{label}: eager vs traced gradient mismatch max_err={max_err:e} (tol={tol:e})"
    );
}

fn eager_real_scalar_loss(
    eager: &Arc<EagerRuntime>,
    value: &EagerTensor,
    weight_seed: f64,
) -> EagerTensor {
    let shape = value.shape().to_vec();
    let is_complex = value.dtype() == DType::C64;
    let total: usize = shape.iter().product();
    let weight_tensor = if is_complex {
        let data: Vec<_> = (0..total)
            .map(|i| {
                let x = (i + 1) as f64 * 0.29 + weight_seed;
                Complex64::new(x.sin(), 0.5 * x.cos())
            })
            .collect();
        Tensor::from_vec_col_major(shape.clone(), data).unwrap()
    } else {
        let data: Vec<_> = (0..total)
            .map(|i| ((i + 1) as f64 * 0.29 + weight_seed).sin())
            .collect();
        Tensor::from_vec_col_major(shape.clone(), data).unwrap()
    };
    let weight = eager.constant_from(weight_tensor).unwrap();
    let axes: Vec<isize> = (0..shape.len()).map(|a| a as isize).collect();
    eager
        .with_eager_session(&mut CpuEngine::serial(), |s| {
            let prod = s.mul(value, &weight)?;
            let sum = if axes.is_empty() {
                prod
            } else {
                s.reduce_sum(&prod, Some(&axes))?
            };
            if is_complex {
                let conj = s.conj(&sum)?;
                let twice_real = s.add(&sum, &conj)?;
                s.cast(&twice_real, DType::F64)
            } else {
                Ok(sum)
            }
        })
        .unwrap()
}

fn traced_real_scalar_loss(
    trace: &TraceContext,
    value: &TracedTensor,
    weight_seed: f64,
) -> TracedTensor {
    let shape: Vec<usize> = value.concrete_shape().unwrap();
    let is_complex = value.dtype() == DType::C64;
    let total: usize = shape.iter().product();
    let weight = if is_complex {
        let data: Vec<_> = (0..total)
            .map(|i| {
                let x = (i + 1) as f64 * 0.29 + weight_seed;
                Complex64::new(x.sin(), 0.5 * x.cos())
            })
            .collect();
        trace.from_vec_col_major(shape.clone(), data).unwrap()
    } else {
        let data: Vec<_> = (0..total)
            .map(|i| ((i + 1) as f64 * 0.29 + weight_seed).sin())
            .collect();
        trace.from_vec_col_major(shape.clone(), data).unwrap()
    };
    let axes: Vec<isize> = (0..shape.len()).map(|a| a as isize).collect();
    let prod = value.mul(&weight).unwrap();
    let sum = if axes.is_empty() {
        prod
    } else {
        prod.reduce_sum(Some(&axes)).unwrap()
    };
    if is_complex {
        let twice_real = sum.add(&sum.conj().unwrap()).unwrap();
        twice_real.cast(DType::F64).unwrap()
    } else {
        sum
    }
}

fn make_traced_input(trace: &TraceContext, tensor: &Tensor) -> TracedTensor {
    let shape = tensor.shape().to_vec();
    match tensor.dtype() {
        DType::F64 => trace
            .from_vec_col_major(shape, tensor.as_slice::<f64>().unwrap().to_vec())
            .unwrap(),
        DType::C64 => trace
            .from_vec_col_major(shape, tensor.as_slice::<Complex64>().unwrap().to_vec())
            .unwrap(),
        other => panic!("unexpected dtype {other:?} for traced input"),
    }
}

#[test]
fn eager_and_traced_backward_parity_for_factor_only_decompositions() {
    let (ad, eager) = build_ad_and_eager();

    // SVD: tall, square, wide, batched; F64 and C64.
    for complex in [false, true] {
        for shape in [
            vec![3, 3],
            vec![4, 3],
            vec![3, 4],
            vec![3, 4, 2],
            vec![4, 3, 2],
        ] {
            let label = format!("svd_{shape:?}_complex={complex}");
            let input_data = make_general_matrix(&shape, complex, 0.1);
            let x_e = eager.variable_from(clone_host_tensor(&input_data)).unwrap();
            // Non-leaf intermediate A so eager residual retention is exercised, then dropped.
            let loss_e = {
                let a_e = eager
                    .with_eager_session(&mut CpuEngine::serial(), |s| s.add(&x_e, &x_e))
                    .unwrap();
                let Svd { u, s, vh } = eager
                    .with_eager_session(&mut CpuEngine::serial(), |s| s.svd(&a_e))
                    .unwrap();
                drop(a_e);
                let lu = eager_real_scalar_loss(&eager, &u, 0.2);
                let ls = eager_real_scalar_loss(&eager, &s, 0.4);
                let lv = eager_real_scalar_loss(&eager, &vh, 0.6);
                eager
                    .with_eager_session(&mut CpuEngine::serial(), |s| {
                        let tmp = s.add(&lu, &ls)?;
                        s.add(&tmp, &lv)
                    })
                    .unwrap()
            };
            let grad_e = eager
                .with_eager_session(&mut CpuEngine::serial(), |s| s.grad(&loss_e, &x_e))
                .unwrap();

            let trace = TraceContext::new();
            let x_t = make_traced_input(&trace, &input_data);
            let a_t = x_t.add(&x_t).unwrap();
            let Svd { u, s, vh } = a_t.svd().unwrap();
            let loss_t = traced_real_scalar_loss(&trace, &u, 0.2)
                .add(&traced_real_scalar_loss(&trace, &s, 0.4))
                .unwrap()
                .add(&traced_real_scalar_loss(&trace, &vh, 0.6))
                .unwrap();
            let grad_t = eval_traced(&ad.grad(&loss_t, &x_t).unwrap());
            assert_tensors_close(&label, &grad_e, &grad_t, 1e-10);
        }
    }

    // QR: tall, square, wide, batched; F64 and C64.
    for complex in [false, true] {
        for shape in [vec![3, 3], vec![4, 3], vec![3, 4], vec![3, 4, 2]] {
            let label = format!("qr_{shape:?}_complex={complex}");
            let input_data = make_general_matrix(&shape, complex, 0.3);
            let x_e = eager.variable_from(clone_host_tensor(&input_data)).unwrap();
            let loss_e = {
                let a_e = eager
                    .with_eager_session(&mut CpuEngine::serial(), |s| s.add(&x_e, &x_e))
                    .unwrap();
                let Qr { q, r } = eager
                    .with_eager_session(&mut CpuEngine::serial(), |s| s.qr(&a_e))
                    .unwrap();
                drop(a_e);
                let lq = eager_real_scalar_loss(&eager, &q, 0.5);
                let lr = eager_real_scalar_loss(&eager, &r, 0.7);
                eager
                    .with_eager_session(&mut CpuEngine::serial(), |s| s.add(&lq, &lr))
                    .unwrap()
            };
            let grad_e = eager
                .with_eager_session(&mut CpuEngine::serial(), |s| s.grad(&loss_e, &x_e))
                .unwrap();

            let trace = TraceContext::new();
            let x_t = make_traced_input(&trace, &input_data);
            let a_t = x_t.add(&x_t).unwrap();
            let Qr { q, r } = a_t.qr().unwrap();
            let loss_t = traced_real_scalar_loss(&trace, &q, 0.5)
                .add(&traced_real_scalar_loss(&trace, &r, 0.7))
                .unwrap();
            let grad_t = eval_traced(&ad.grad(&loss_t, &x_t).unwrap());
            assert_tensors_close(&label, &grad_e, &grad_t, 1e-10);
        }
    }

    // Eigh & Cholesky: square & batched; F64 and C64.
    for complex in [false, true] {
        for shape in [vec![3, 3], vec![3, 3, 2]] {
            let spd_data = make_spd_matrix(&shape, complex, 0.5);

            // Eigh
            let label = format!("eigh_{shape:?}_complex={complex}");
            let x_e = eager.variable_from(clone_host_tensor(&spd_data)).unwrap();
            let loss_e = {
                let a_e = eager
                    .with_eager_session(&mut CpuEngine::serial(), |s| s.add(&x_e, &x_e))
                    .unwrap();
                let Eigh { values, vectors } = eager
                    .with_eager_session(&mut CpuEngine::serial(), |s| s.eigh(&a_e))
                    .unwrap();
                drop(a_e);
                let lw = eager_real_scalar_loss(&eager, &values, 0.1);
                let lv = eager_real_scalar_loss(&eager, &vectors, 0.3);
                eager
                    .with_eager_session(&mut CpuEngine::serial(), |s| s.add(&lw, &lv))
                    .unwrap()
            };
            let grad_e = eager
                .with_eager_session(&mut CpuEngine::serial(), |s| s.grad(&loss_e, &x_e))
                .unwrap();

            let trace = TraceContext::new();
            let x_t = make_traced_input(&trace, &spd_data);
            let a_t = x_t.add(&x_t).unwrap();
            let Eigh { values, vectors } = a_t.eigh().unwrap();
            let loss_t = traced_real_scalar_loss(&trace, &values, 0.1)
                .add(&traced_real_scalar_loss(&trace, &vectors, 0.3))
                .unwrap();
            let grad_t = eval_traced(&ad.grad(&loss_t, &x_t).unwrap());
            assert_tensors_close(&label, &grad_e, &grad_t, 1e-10);

            // Cholesky
            let label = format!("cholesky_{shape:?}_complex={complex}");
            let x_e = eager.variable_from(clone_host_tensor(&spd_data)).unwrap();
            let loss_e = {
                let a_e = eager
                    .with_eager_session(&mut CpuEngine::serial(), |s| s.add(&x_e, &x_e))
                    .unwrap();
                let chol = eager
                    .with_eager_session(&mut CpuEngine::serial(), |s| s.cholesky(&a_e))
                    .unwrap();
                drop(a_e);
                eager_real_scalar_loss(&eager, &chol, 0.9)
            };
            let grad_e = eager
                .with_eager_session(&mut CpuEngine::serial(), |s| s.grad(&loss_e, &x_e))
                .unwrap();

            let trace = TraceContext::new();
            let x_t = make_traced_input(&trace, &spd_data);
            let a_t = x_t.add(&x_t).unwrap();
            let chol = a_t.cholesky().unwrap();
            let loss_t = traced_real_scalar_loss(&trace, &chol, 0.9);
            let grad_t = eval_traced(&ad.grad(&loss_t, &x_t).unwrap());
            assert_tensors_close(&label, &grad_e, &grad_t, 1e-10);
        }
    }

    // LU & FullPivLu: square, tall, wide, batched; F64 and C64.
    for complex in [false, true] {
        for shape in [vec![3, 3], vec![4, 3], vec![3, 4], vec![3, 3, 2]] {
            let input_data = make_general_matrix(&shape, complex, 0.7);
            let label = format!("lu_{shape:?}_complex={complex}");
            let x_e = eager.variable_from(clone_host_tensor(&input_data)).unwrap();
            let loss_e = {
                let a_e = eager
                    .with_eager_session(&mut CpuEngine::serial(), |s| s.add(&x_e, &x_e))
                    .unwrap();
                let Lu { l, u, .. } = eager
                    .with_eager_session(&mut CpuEngine::serial(), |s| s.lu(&a_e))
                    .unwrap();
                drop(a_e);
                let ll = eager_real_scalar_loss(&eager, &l, 0.2);
                let lu = eager_real_scalar_loss(&eager, &u, 0.8);
                eager
                    .with_eager_session(&mut CpuEngine::serial(), |s| s.add(&ll, &lu))
                    .unwrap()
            };
            let grad_e = eager
                .with_eager_session(&mut CpuEngine::serial(), |s| s.grad(&loss_e, &x_e))
                .unwrap();

            let trace = TraceContext::new();
            let x_t = make_traced_input(&trace, &input_data);
            let a_t = x_t.add(&x_t).unwrap();
            let Lu { l, u, .. } = a_t.lu().unwrap();
            let loss_t = traced_real_scalar_loss(&trace, &l, 0.2)
                .add(&traced_real_scalar_loss(&trace, &u, 0.8))
                .unwrap();
            let grad_t = eval_traced(&ad.grad(&loss_t, &x_t).unwrap());
            assert_tensors_close(&label, &grad_e, &grad_t, 1e-10);
        }

        for shape in [vec![3, 3], vec![4, 3], vec![3, 4]] {
            let input_data = make_general_matrix(&shape, complex, 0.8);
            let label = format!("full_piv_lu_{shape:?}_complex={complex}");
            let x_e = eager.variable_from(clone_host_tensor(&input_data)).unwrap();
            let loss_e = {
                let a_e = eager
                    .with_eager_session(&mut CpuEngine::serial(), |s| s.add(&x_e, &x_e))
                    .unwrap();
                let FullPivLu { l, u, .. } = eager
                    .with_eager_session(&mut CpuEngine::serial(), |s| s.full_piv_lu(&a_e))
                    .unwrap();
                drop(a_e);
                let ll = eager_real_scalar_loss(&eager, &l, 0.2);
                let lu = eager_real_scalar_loss(&eager, &u, 0.8);
                eager
                    .with_eager_session(&mut CpuEngine::serial(), |s| s.add(&ll, &lu))
                    .unwrap()
            };
            let grad_e = eager
                .with_eager_session(&mut CpuEngine::serial(), |s| s.grad(&loss_e, &x_e))
                .unwrap();

            let trace = TraceContext::new();
            let x_t = make_traced_input(&trace, &input_data);
            let a_t = x_t.add(&x_t).unwrap();
            let FullPivLu { l, u, .. } = a_t.full_piv_lu().unwrap();
            let loss_t = traced_real_scalar_loss(&trace, &l, 0.2)
                .add(&traced_real_scalar_loss(&trace, &u, 0.8))
                .unwrap();
            let grad_t = eval_traced(&ad.grad(&loss_t, &x_t).unwrap());
            assert_tensors_close(&label, &grad_e, &grad_t, 1e-10);
        }
    }
}

#[test]
fn eager_and_traced_backward_parity_for_solve_eig_slogdet_and_values() {
    let (ad, eager) = build_ad_and_eager();

    for complex in [false, true] {
        // Solve, TriangularSolve, FullPivLuSolve (omitting RHS B from residuals).
        for shape in [vec![3, 3], vec![3, 3, 2]] {
            let a_data = make_general_matrix(&shape, complex, 1.1);
            let b_shape = if shape.len() == 2 {
                vec![3, 2]
            } else {
                vec![3, 2, 2]
            };
            let b_data = make_general_matrix(&b_shape, complex, 1.5);

            // Solve (LuFactorSolve)
            let label = format!("solve_{shape:?}_complex={complex}");
            let xa_e = eager.variable_from(clone_host_tensor(&a_data)).unwrap();
            let xb_e = eager.variable_from(clone_host_tensor(&b_data)).unwrap();
            let loss_e = {
                let b_mid = eager
                    .with_eager_session(&mut CpuEngine::serial(), |s| s.add(&xb_e, &xb_e))
                    .unwrap();
                let sol = eager
                    .with_eager_session(&mut CpuEngine::serial(), |s| s.solve(&xa_e, &b_mid))
                    .unwrap();
                drop(b_mid);
                eager_real_scalar_loss(&eager, &sol, 0.4)
            };
            let ga_e = eager
                .with_eager_session(&mut CpuEngine::serial(), |s| s.grad(&loss_e, &xa_e))
                .unwrap();
            let gb_e = eager
                .with_eager_session(&mut CpuEngine::serial(), |s| s.grad(&loss_e, &xb_e))
                .unwrap();

            let trace = TraceContext::new();
            let xa_t = make_traced_input(&trace, &a_data);
            let xb_t = make_traced_input(&trace, &b_data);
            let b_mid_t = xb_t.add(&xb_t).unwrap();
            let sol_t = xa_t.solve(&b_mid_t).unwrap();
            let loss_t = traced_real_scalar_loss(&trace, &sol_t, 0.4);
            let ga_t = eval_traced(&ad.grad(&loss_t, &xa_t).unwrap());
            let gb_t = eval_traced(&ad.grad(&loss_t, &xb_t).unwrap());
            assert_tensors_close(&format!("{label}_ga"), &ga_e, &ga_t, 1e-10);
            assert_tensors_close(&format!("{label}_gb"), &gb_e, &gb_t, 1e-10);

            // TriangularSolve
            let label = format!("triangular_solve_{shape:?}_complex={complex}");
            let xa_e = eager.variable_from(clone_host_tensor(&a_data)).unwrap();
            let xb_e = eager.variable_from(clone_host_tensor(&b_data)).unwrap();
            let opts = TriangularSolveOptions::default();
            let loss_e = {
                let b_mid = eager
                    .with_eager_session(&mut CpuEngine::serial(), |s| s.add(&xb_e, &xb_e))
                    .unwrap();
                let sol = eager
                    .with_eager_session(&mut CpuEngine::serial(), |s| {
                        s.triangular_solve_with(&xa_e, &b_mid, &opts)
                    })
                    .unwrap();
                drop(b_mid);
                eager_real_scalar_loss(&eager, &sol, 0.6)
            };
            let ga_e = eager
                .with_eager_session(&mut CpuEngine::serial(), |s| s.grad(&loss_e, &xa_e))
                .unwrap();
            let gb_e = eager
                .with_eager_session(&mut CpuEngine::serial(), |s| s.grad(&loss_e, &xb_e))
                .unwrap();

            let trace = TraceContext::new();
            let xa_t = make_traced_input(&trace, &a_data);
            let xb_t = make_traced_input(&trace, &b_data);
            let b_mid_t = xb_t.add(&xb_t).unwrap();
            let sol_t = xa_t.triangular_solve_with(&b_mid_t, &opts).unwrap();
            let loss_t = traced_real_scalar_loss(&trace, &sol_t, 0.6);
            let ga_t = eval_traced(&ad.grad(&loss_t, &xa_t).unwrap());
            let gb_t = eval_traced(&ad.grad(&loss_t, &xb_t).unwrap());
            assert_tensors_close(&format!("{label}_ga"), &ga_e, &ga_t, 1e-10);
            assert_tensors_close(&format!("{label}_gb"), &gb_e, &gb_t, 1e-10);

            // FullPivLuSolve
            let label = format!("full_piv_lu_solve_{shape:?}_complex={complex}");
            let xa_e = eager.variable_from(clone_host_tensor(&a_data)).unwrap();
            let xb_e = eager.variable_from(clone_host_tensor(&b_data)).unwrap();
            let loss_e = {
                let b_mid = eager
                    .with_eager_session(&mut CpuEngine::serial(), |s| s.add(&xb_e, &xb_e))
                    .unwrap();
                let sol = eager
                    .with_eager_session(&mut CpuEngine::serial(), |s| {
                        s.full_piv_lu_solve(&xa_e, &b_mid)
                    })
                    .unwrap();
                drop(b_mid);
                eager_real_scalar_loss(&eager, &sol, 0.8)
            };
            let ga_e = eager
                .with_eager_session(&mut CpuEngine::serial(), |s| s.grad(&loss_e, &xa_e))
                .unwrap();
            let gb_e = eager
                .with_eager_session(&mut CpuEngine::serial(), |s| s.grad(&loss_e, &xb_e))
                .unwrap();

            let trace = TraceContext::new();
            let xa_t = make_traced_input(&trace, &a_data);
            let xb_t = make_traced_input(&trace, &b_data);
            let b_mid_t = xb_t.add(&xb_t).unwrap();
            let sol_t = xa_t.full_piv_lu_solve(&b_mid_t).unwrap();
            let loss_t = traced_real_scalar_loss(&trace, &sol_t, 0.8);
            let ga_t = eval_traced(&ad.grad(&loss_t, &xa_t).unwrap());
            let gb_t = eval_traced(&ad.grad(&loss_t, &xb_t).unwrap());
            assert_tensors_close(&format!("{label}_ga"), &ga_e, &ga_t, 1e-10);
            assert_tensors_close(&format!("{label}_gb"), &gb_e, &gb_t, 1e-10);

            // Slogdet (`log_abs_det` exercises LogAbsDetFromLuFactor in traced AD
            // and LU in eager AD; traced `sign` for complex exercises SignDetFromLuFactor).
            let label = format!("slogdet_log_abs_det_{shape:?}_complex={complex}");
            let x_e = eager.variable_from(clone_host_tensor(&a_data)).unwrap();
            let Slogdet { log_abs_det, .. } = eager
                .with_eager_session(&mut CpuEngine::serial(), |s| s.slogdet(&x_e))
                .unwrap();
            let loss_e = eager_real_scalar_loss(&eager, &log_abs_det, 0.2);
            let grad_e = eager
                .with_eager_session(&mut CpuEngine::serial(), |s| s.grad(&loss_e, &x_e))
                .unwrap();

            let trace = TraceContext::new();
            let x_t = make_traced_input(&trace, &a_data);
            let Slogdet { log_abs_det, .. } = x_t.slogdet().unwrap();
            let loss_t = traced_real_scalar_loss(&trace, &log_abs_det, 0.2);
            let grad_t = eval_traced(&ad.grad(&loss_t, &x_t).unwrap());
            assert_tensors_close(&label, &grad_e, &grad_t, 1e-10);

            if complex {
                let trace = TraceContext::new();
                let x_t = make_traced_input(&trace, &a_data);
                let Slogdet { sign, log_abs_det } = x_t.slogdet().unwrap();
                let loss_t = traced_real_scalar_loss(&trace, &log_abs_det, 0.2)
                    .add(&traced_real_scalar_loss(&trace, &sign, 0.5))
                    .unwrap();
                let grad_t = eval_traced(&ad.grad(&loss_t, &x_t).unwrap());
                assert!(
                    grad_t
                        .as_slice::<Complex64>()
                        .unwrap()
                        .iter()
                        .all(|z| z.re.is_finite() && z.im.is_finite()),
                    "traced complex slogdet (sign + log_abs_det) gradient must be finite for {shape:?}"
                );
            }
        }

        // Eig (eigenvalues only, drops A and W from residuals) + EigVals, EighVals, SvdVals.
        let sq_data = make_general_matrix(&[3, 3], complex, 1.9);
        let spd_data = make_spd_matrix(&[3, 3], complex, 2.1);

        // Eig
        let x_e = eager.variable_from(clone_host_tensor(&sq_data)).unwrap();
        let loss_e = {
            let a_e = eager
                .with_eager_session(&mut CpuEngine::serial(), |s| s.add(&x_e, &x_e))
                .unwrap();
            let Eig { values, .. } = eager
                .with_eager_session(&mut CpuEngine::serial(), |s| s.eig(&a_e))
                .unwrap();
            drop(a_e);
            eager_real_scalar_loss(&eager, &values, 0.3)
        };
        let grad_e = eager
            .with_eager_session(&mut CpuEngine::serial(), |s| s.grad(&loss_e, &x_e))
            .unwrap();
        let trace = TraceContext::new();
        let x_t = make_traced_input(&trace, &sq_data);
        let Eig { values, .. } = x_t.add(&x_t).unwrap().eig().unwrap();
        let loss_t = traced_real_scalar_loss(&trace, &values, 0.3);
        let grad_t = eval_traced(&ad.grad(&loss_t, &x_t).unwrap());
        assert_tensors_close(&format!("eig_complex={complex}"), &grad_e, &grad_t, 1e-10);

        // SvdVals
        let x_e = eager.variable_from(clone_host_tensor(&sq_data)).unwrap();
        let vals_e = eager
            .with_eager_session(&mut CpuEngine::serial(), |s| s.svdvals(&x_e))
            .unwrap();
        let loss_e = eager_real_scalar_loss(&eager, &vals_e, 0.4);
        let grad_e = eager
            .with_eager_session(&mut CpuEngine::serial(), |s| s.grad(&loss_e, &x_e))
            .unwrap();
        let trace = TraceContext::new();
        let x_t = make_traced_input(&trace, &sq_data);
        let vals_t = x_t.svdvals().unwrap();
        let loss_t = traced_real_scalar_loss(&trace, &vals_t, 0.4);
        let grad_t = eval_traced(&ad.grad(&loss_t, &x_t).unwrap());
        assert_tensors_close(
            &format!("svdvals_complex={complex}"),
            &grad_e,
            &grad_t,
            1e-10,
        );

        // EighVals
        let x_e = eager.variable_from(clone_host_tensor(&spd_data)).unwrap();
        let vals_e = eager
            .with_eager_session(&mut CpuEngine::serial(), |s| s.eigvalsh(&x_e))
            .unwrap();
        let loss_e = eager_real_scalar_loss(&eager, &vals_e, 0.5);
        let grad_e = eager
            .with_eager_session(&mut CpuEngine::serial(), |s| s.grad(&loss_e, &x_e))
            .unwrap();
        let trace = TraceContext::new();
        let x_t = make_traced_input(&trace, &spd_data);
        let vals_t = x_t.eigvalsh().unwrap();
        let loss_t = traced_real_scalar_loss(&trace, &vals_t, 0.5);
        let grad_t = eval_traced(&ad.grad(&loss_t, &x_t).unwrap());
        assert_tensors_close(
            &format!("eigvalsh_complex={complex}"),
            &grad_e,
            &grad_t,
            1e-10,
        );

        // EigVals
        let x_e = eager.variable_from(clone_host_tensor(&sq_data)).unwrap();
        let vals_e = eager
            .with_eager_session(&mut CpuEngine::serial(), |s| s.eigvals(&x_e))
            .unwrap();
        let loss_e = eager_real_scalar_loss(&eager, &vals_e, 0.6);
        let grad_e = eager
            .with_eager_session(&mut CpuEngine::serial(), |s| s.grad(&loss_e, &x_e))
            .unwrap();
        let trace = TraceContext::new();
        let x_t = make_traced_input(&trace, &sq_data);
        let vals_t = x_t.eigvals().unwrap();
        let loss_t = traced_real_scalar_loss(&trace, &vals_t, 0.6);
        let grad_t = eval_traced(&ad.grad(&loss_t, &x_t).unwrap());
        assert_tensors_close(
            &format!("eigvals_complex={complex}"),
            &grad_e,
            &grad_t,
            1e-10,
        );
    }
}
