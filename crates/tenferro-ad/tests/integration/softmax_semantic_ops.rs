//! `softmax` / `log_softmax` as one semantic op (#3138 M2, PR-1): the trace records
//! one node, the direct API, eager and traced execution reach the CPU `SoftmaxRow`
//! kernel once with the same bits, and the op's own AD rules agree with AD of the
//! composite reference and with finite differences on fixed inputs.

use std::sync::{Arc, OnceLock};

use crate::support::{cpu_runtime, RunTraced};
use tenferro_ad::{EagerRuntime, EagerTensor, TracedTensorAdExt};
use tenferro_cpu::{cpu_softmax_row_kernel_count, CpuEngine};
use tenferro_runtime::program::{CoreSemanticOp, SemanticOpRef};
use tenferro_runtime::{CoreOps, DType, Runtime, Tensor, TraceContext};

/// Longer than the 32 KiB on-chip row of the CPU kernel for `f64`.
const LONG_ROW: usize = 5_000;

fn ctx() -> Arc<EagerRuntime> {
    static CTX: OnceLock<Arc<EagerRuntime>> = OnceLock::new();
    CTX.get_or_init(|| EagerRuntime::new().unwrap()).clone()
}

fn runtime() -> &'static Runtime {
    static RUNTIME: OnceLock<Runtime> = OnceLock::new();
    RUNTIME.get_or_init(cpu_runtime)
}

fn tensor(shape: &[usize], data: &[f64]) -> Tensor {
    Tensor::from_vec_col_major(shape.to_vec(), data.to_vec()).unwrap()
}

fn data(tensor: &Tensor) -> Vec<f64> {
    tensor.as_slice::<f64>().unwrap().to_vec()
}

fn points(n: usize, step: f64) -> Vec<f64> {
    (0..n).map(|i| (i as f64 * step).sin() * 3.0).collect()
}

/// Scalar reference over the column-major `[inner, axis_len, outer]` view.
fn reference(shape: &[usize], axis: usize, x: &[f64], log: bool) -> Vec<f64> {
    let inner: usize = shape[..axis].iter().product();
    let len = shape[axis];
    let outer: usize = shape[axis + 1..].iter().product();
    let mut out = vec![0.0; x.len()];
    for o in 0..outer {
        for i in 0..inner {
            let at = |j: usize| i + inner * (j + len * o);
            let max = (0..len).map(|j| x[at(j)]).fold(f64::NEG_INFINITY, f64::max);
            let sum: f64 = (0..len).map(|j| (x[at(j)] - max).exp()).sum();
            for j in 0..len {
                let shifted = x[at(j)] - max;
                out[at(j)] = if log {
                    shifted - sum.ln()
                } else {
                    shifted.exp() / sum
                };
            }
        }
    }
    out
}

fn assert_close(got: &[f64], want: &[f64], tolerance: f64, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}");
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        assert!((g - w).abs() <= tolerance, "{what}: index {i}: {g} vs {w}");
    }
}

fn counted<R>(f: impl FnOnce() -> R) -> (R, u64) {
    let before = cpu_softmax_row_kernel_count();
    let value = f();
    (value, cpu_softmax_row_kernel_count() - before)
}

fn value_of(t: &EagerTensor) -> Vec<f64> {
    data(
        &t.runtime()
            .with_eager_session(&mut CpuEngine::serial(), |s| s.duplicate_value(t))
            .unwrap(),
    )
}

fn cases() -> Vec<(Vec<usize>, usize)> {
    vec![
        (vec![3, 4], 0),
        (vec![3, 4], 1),
        (vec![2, 3, 4], 1),
        (vec![2, 3, 4], 2),
        (vec![LONG_ROW, 2], 0),
        (vec![2, LONG_ROW], 1),
    ]
}

#[test]
fn every_surface_reaches_the_row_kernel_once_with_the_same_bits() {
    for (shape, axis) in cases() {
        let x = points(shape.iter().product(), 0.37);
        for log in [false, true] {
            let what = format!("shape={shape:?} axis={axis} log={log}");
            let host = tensor(&shape, &x);
            let axis_arg = axis as isize;

            let (direct, entries) = counted(|| {
                let mut engine = CpuEngine::serial();
                if log {
                    data(&host.log_softmax(axis_arg, &mut engine).unwrap())
                } else {
                    data(&host.softmax(axis_arg, &mut engine).unwrap())
                }
            });
            assert_eq!(entries, 1, "{what}: direct");
            assert_close(&direct, &reference(&shape, axis, &x, log), 1e-13, &what);

            for tracked in [false, true] {
                let input = if tracked {
                    ctx().variable_from(tensor(&shape, &x)).unwrap()
                } else {
                    ctx().constant_from(tensor(&shape, &x)).unwrap()
                };
                let (got, entries) = counted(|| {
                    let y = ctx()
                        .with_eager_session(&mut CpuEngine::serial(), |s| {
                            if log {
                                s.log_softmax(&input, axis_arg)
                            } else {
                                s.softmax(&input, axis_arg)
                            }
                        })
                        .unwrap();
                    value_of(&y)
                });
                assert_eq!(entries, 1, "{what}: eager tracked={tracked}");
                assert_eq!(got, direct, "{what}: eager tracked={tracked}");
            }

            let trace = TraceContext::new();
            let xt = trace
                .from_tensor_concrete_shape(tensor(&shape, &x))
                .unwrap();
            let y = if log {
                xt.log_softmax(axis_arg).unwrap()
            } else {
                xt.softmax(axis_arg).unwrap()
            };
            let ops: Vec<CoreSemanticOp> = trace
                .frozen_snapshot(&[y.trace_value()])
                .unwrap()
                .program
                .operations()
                .filter_map(|operation| match operation.op() {
                    SemanticOpRef::Core(op) => Some(op.clone()),
                    _ => None,
                })
                .collect();
            assert_eq!(ops, vec![CoreSemanticOp::Softmax { axis, log }], "{what}");
            let (traced, entries) = counted(|| data(&y.run_with(runtime()).unwrap()));
            assert_eq!(entries, 1, "{what}: traced");
            assert_eq!(traced, direct, "{what}: traced");
        }
    }
}

/// Reverse mode of `sum(y * w)` through the semantic op (traced and eager), through
/// AD of the composite reference (tracked masked softmax with an all-true mask) and
/// by central differences.
#[test]
fn gradient_matches_the_composite_path_and_finite_differences() {
    for (shape, axis) in cases() {
        let n: usize = shape.iter().product();
        let x = points(n, 0.37);
        let w = points(n, 0.71);
        let axis_arg = axis as isize;
        for log in [false, true] {
            let what = format!("shape={shape:?} axis={axis} log={log}");

            let eager_gradient = |composite: bool| {
                let input = ctx().variable_from(tensor(&shape, &x)).unwrap();
                let mask = ctx()
                    .constant_from(
                        Tensor::from_vec_col_major(shape.clone(), vec![true; n]).unwrap(),
                    )
                    .unwrap();
                let cotangent = ctx().constant_from(tensor(&shape, &w)).unwrap();
                let gradient = ctx()
                    .with_eager_session(&mut CpuEngine::serial(), |s| {
                        let y = match (composite, log) {
                            (false, false) => s.softmax(&input, axis_arg),
                            (false, true) => s.log_softmax(&input, axis_arg),
                            (true, false) => s.masked_softmax(&input, &mask, axis_arg),
                            (true, true) => s.masked_log_softmax(&input, &mask, axis_arg),
                        }?;
                        s.vjp(&y, &input, &cotangent)
                    })
                    .unwrap();
                value_of(&gradient)
            };
            let semantic = eager_gradient(false);
            assert_close(&semantic, &eager_gradient(true), 1e-12, &what);

            let trace = TraceContext::new();
            let xt = trace
                .from_tensor_concrete_shape(tensor(&shape, &x))
                .unwrap();
            let wt = trace
                .from_tensor_concrete_shape(tensor(&shape, &w))
                .unwrap();
            let y = if log {
                xt.log_softmax(axis_arg).unwrap()
            } else {
                xt.softmax(axis_arg).unwrap()
            };
            let traced = (&y * &wt)
                .unwrap()
                .reduce_sum(None)
                .unwrap()
                .grad(&xt)
                .unwrap()
                .run_with(runtime())
                .unwrap();
            assert_close(&data(&traced), &semantic, 1e-12, &what);

            let loss = |x: &[f64]| -> f64 {
                reference(&shape, axis, x, log)
                    .iter()
                    .zip(&w)
                    .map(|(y, w)| y * w)
                    .sum()
            };
            let step = 1e-6;
            for index in [0, n / 2, n - 1] {
                let mut plus = x.clone();
                plus[index] += step;
                let mut minus = x.clone();
                minus[index] -= step;
                let numeric = (loss(&plus) - loss(&minus)) / (2.0 * step);
                assert!(
                    (semantic[index] - numeric).abs() < 1e-6,
                    "{what}: index {index}: {} vs finite difference {numeric}",
                    semantic[index]
                );
            }
        }
    }
}

/// Forward mode and a second derivative, against central differences.
#[test]
fn jvp_and_second_derivative_match_finite_differences() {
    let shape = [2_usize, 3];
    let x = points(6, 0.37);
    let v = points(6, 0.71);
    let step = 1e-5;
    let shifted =
        |sign: f64| -> Vec<f64> { x.iter().zip(&v).map(|(x, v)| x + sign * step * v).collect() };
    for log in [false, true] {
        let trace = TraceContext::new();
        let xt = trace
            .from_tensor_concrete_shape(tensor(&shape, &x))
            .unwrap();
        let vt = trace
            .from_tensor_concrete_shape(tensor(&shape, &v))
            .unwrap();
        let y = if log {
            xt.log_softmax(1).unwrap()
        } else {
            xt.softmax(1).unwrap()
        };
        let jvp = y.jvp(&xt, &vt).unwrap().run_with(runtime()).unwrap();
        let plus = reference(&shape, 1, &shifted(1.0), log);
        let minus = reference(&shape, 1, &shifted(-1.0), log);
        let numeric: Vec<f64> = plus
            .iter()
            .zip(&minus)
            .map(|(p, m)| (p - m) / (2.0 * step))
            .collect();
        assert_close(&data(&jvp), &numeric, 1e-8, "jvp");

        // Hessian-vector product of sum(y * y): the derivative of the gradient.
        let gradient_at = |point: &[f64]| -> Vec<f64> {
            let trace = TraceContext::new();
            let xt = trace
                .from_tensor_concrete_shape(tensor(&shape, point))
                .unwrap();
            let y = if log {
                xt.log_softmax(1).unwrap()
            } else {
                xt.softmax(1).unwrap()
            };
            let g = (&y * &y)
                .unwrap()
                .reduce_sum(None)
                .unwrap()
                .grad(&xt)
                .unwrap()
                .run_with(runtime())
                .unwrap();
            data(&g)
        };
        let g = (&y * &y)
            .unwrap()
            .reduce_sum(None)
            .unwrap()
            .grad(&xt)
            .unwrap();
        let hvp = g.jvp(&xt, &vt).unwrap().run_with(runtime()).unwrap();
        let numeric: Vec<f64> = gradient_at(&shifted(1.0))
            .iter()
            .zip(&gradient_at(&shifted(-1.0)))
            .map(|(p, m)| (p - m) / (2.0 * step))
            .collect();
        assert_close(&data(&hvp), &numeric, 1e-7, "hvp");
    }
}

/// The runtime of the input is checked before the dtype and the axis.
#[test]
fn eager_softmax_validates_runtime_then_dtype_then_axis() {
    let other = EagerRuntime::new().unwrap();
    let foreign = other
        .constant_from(Tensor::from_vec_col_major(vec![2], vec![1_i32, 2]).unwrap())
        .unwrap();
    let local = ctx()
        .constant_from(Tensor::from_vec_col_major(vec![2], vec![1_i32, 2]).unwrap())
        .unwrap();
    let error = |input: &EagerTensor| {
        ctx()
            .with_eager_session(&mut CpuEngine::serial(), |s| s.softmax(input, 3))
            .unwrap_err()
    };
    assert!(matches!(
        error(&foreign),
        tenferro_ad::Error::ContextMismatch { .. }
    ));
    let message = error(&local).to_string();
    assert!(message.contains("F32/F64"), "{message}");
    assert_eq!(local.dtype(), DType::I32);
}
