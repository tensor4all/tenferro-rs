//! The softmax family as one semantic op (#3138 M2, PR-1): the trace records one
//! node, the direct API, eager and traced execution reach the CPU `SoftmaxRow`
//! kernel once with the same bits, the first-order backward pass reaches the row
//! VJP kernel once, and the AD rules agree with closed forms and with finite
//! differences on fixed inputs, masked and unmasked.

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
            assert_eq!(
                ops,
                vec![CoreSemanticOp::Softmax {
                    axis,
                    log,
                    masked: false
                }],
                "{what}"
            );
            let (traced, entries) = counted(|| data(&y.run_with(runtime()).unwrap()));
            assert_eq!(entries, 1, "{what}: traced");
            assert_eq!(traced, direct, "{what}: traced");
        }
    }
}

/// Reverse mode of `sum(y * w)` through the semantic op (traced and eager), through
/// the masked form with an all-true mask, and by central differences.
#[test]
fn gradient_matches_the_masked_form_and_finite_differences() {
    for (shape, axis) in cases() {
        let n: usize = shape.iter().product();
        let x = points(n, 0.37);
        let w = points(n, 0.71);
        let axis_arg = axis as isize;
        for log in [false, true] {
            let what = format!("shape={shape:?} axis={axis} log={log}");

            let eager_gradient = |masked: bool| {
                let input = ctx().variable_from(tensor(&shape, &x)).unwrap();
                let mask = ctx()
                    .constant_from(
                        Tensor::from_vec_col_major(shape.clone(), vec![true; n]).unwrap(),
                    )
                    .unwrap();
                let cotangent = ctx().constant_from(tensor(&shape, &w)).unwrap();
                let gradient = ctx()
                    .with_eager_session(&mut CpuEngine::serial(), |s| {
                        let y = match (masked, log) {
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

/// One masked call: shape, axis, mask shape and mask values.
struct MaskedCase {
    shape: Vec<usize>,
    axis: usize,
    mask_shape: Vec<usize>,
    mask: Vec<bool>,
}

impl MaskedCase {
    fn new(shape: &[usize], axis: usize, mask_shape: &[usize]) -> Self {
        let n: usize = mask_shape.iter().product();
        Self {
            shape: shape.to_vec(),
            axis,
            mask_shape: mask_shape.to_vec(),
            mask: (0..n).map(|i| i % 3 != 1).collect(),
        }
    }

    fn len(&self) -> usize {
        self.shape.iter().product()
    }

    fn mask_tensor(&self) -> Tensor {
        Tensor::from_vec_col_major(self.mask_shape.clone(), self.mask.clone()).unwrap()
    }

    /// The mask at every element of `shape`, by right-aligned broadcasting.
    fn full_mask(&self) -> Vec<bool> {
        let lead = self.shape.len() - self.mask_shape.len();
        (0..self.len())
            .map(|flat| {
                let (mut rest, mut offset, mut stride) = (flat, 0, 1);
                for (dim, &extent) in self.shape.iter().enumerate() {
                    let index = rest % extent;
                    rest /= extent;
                    if dim >= lead {
                        let mask_extent = self.mask_shape[dim - lead];
                        offset += stride * (index % mask_extent);
                        stride *= mask_extent;
                    }
                }
                self.mask[offset]
            })
            .collect()
    }

    /// Row starts and the row stride of the `[inner, axis_len, outer]` view.
    fn rows(&self) -> (Vec<usize>, usize, usize) {
        let inner: usize = self.shape[..self.axis].iter().product();
        let len = self.shape[self.axis];
        let starts = (0..self.len())
            .filter(|flat| (flat / inner).is_multiple_of(len))
            .collect();
        (starts, inner, len)
    }

    fn forward(&self, x: &[f64], log: bool) -> Vec<f64> {
        let mask = self.full_mask();
        let mut out = vec![if log { f64::NEG_INFINITY } else { 0.0 }; x.len()];
        let (starts, stride, len) = self.rows();
        for start in starts {
            let row = || (0..len).map(|j| start + j * stride).filter(|&at| mask[at]);
            let max = row().map(|at| x[at]).fold(f64::NEG_INFINITY, f64::max);
            let sum: f64 = row().map(|at| (x[at] - max).exp()).sum();
            for at in row() {
                let shifted = x[at] - max;
                out[at] = if log {
                    shifted - sum.ln()
                } else {
                    shifted.exp() / sum
                };
            }
        }
        out
    }

    /// Closed-form VJP over the kept entries.
    fn gradient(&self, x: &[f64], dy: &[f64], log: bool) -> Vec<f64> {
        let mask = self.full_mask();
        let p = self.forward(x, false);
        let mut out = vec![0.0; x.len()];
        let (starts, stride, len) = self.rows();
        for start in starts {
            let row = || (0..len).map(|j| start + j * stride).filter(|&at| mask[at]);
            let weight = |at: usize| if log { 1.0 } else { p[at] };
            let dot: f64 = row().map(|at| weight(at) * dy[at]).sum();
            for at in row() {
                out[at] = if log {
                    dy[at] - p[at] * dot
                } else {
                    p[at] * (dy[at] - dot)
                };
            }
        }
        out
    }
}

/// Full, lower-rank, unit-dimension and per-row masks, on contiguous, strided and
/// long rows.
fn masked_cases() -> Vec<MaskedCase> {
    vec![
        MaskedCase::new(&[3, 4], 0, &[3, 4]),
        MaskedCase::new(&[3, 4], 1, &[3, 4]),
        MaskedCase::new(&[2, 3, 4], 1, &[3, 4]),
        MaskedCase::new(&[2, 3, 4], 2, &[2, 1, 4]),
        MaskedCase::new(&[3, 4], 0, &[4]),
        MaskedCase::new(&[LONG_ROW, 2], 0, &[LONG_ROW, 1]),
        MaskedCase::new(&[2, LONG_ROW], 1, &[2, LONG_ROW]),
    ]
}

/// Masked entries of `x` hold non-finite values, which the op must ignore.
fn poisoned(case: &MaskedCase, mut values: Vec<f64>) -> Vec<f64> {
    for (index, (value, kept)) in values.iter_mut().zip(case.full_mask()).enumerate() {
        if !kept {
            *value = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY][index % 3];
        }
    }
    values
}

fn traced_masked(
    x: &tenferro_runtime::TracedTensor,
    mask: &tenferro_runtime::TracedTensor,
    axis: usize,
    log: bool,
) -> tenferro_runtime::TracedTensor {
    if log {
        x.masked_log_softmax(mask, axis as isize).unwrap()
    } else {
        x.masked_softmax(mask, axis as isize).unwrap()
    }
}

#[test]
fn every_masked_surface_reaches_the_row_kernel_once_with_the_same_bits() {
    for case in masked_cases() {
        let x = poisoned(&case, points(case.len(), 0.37));
        let host = tensor(&case.shape, &x);
        let mask = case.mask_tensor();
        let axis = case.axis as isize;
        for log in [false, true] {
            let what = format!(
                "shape={:?} axis={axis} mask={:?} log={log}",
                case.shape, case.mask_shape
            );
            let (direct, entries) = counted(|| {
                let mut engine = CpuEngine::serial();
                let y = if log {
                    host.masked_log_softmax(&mask, axis, &mut engine)
                } else {
                    host.masked_softmax(&mask, axis, &mut engine)
                };
                data(&y.unwrap())
            });
            assert_eq!(entries, 1, "{what}: direct");
            for (got, want) in direct.iter().zip(case.forward(&x, log)) {
                assert!(
                    got == &want || (got - want).abs() <= 1e-13,
                    "{what}: {got} vs {want}"
                );
            }

            for tracked in [false, true] {
                let input = if tracked {
                    ctx().variable_from(tensor(&case.shape, &x)).unwrap()
                } else {
                    ctx().constant_from(tensor(&case.shape, &x)).unwrap()
                };
                let mask = ctx().constant_from(case.mask_tensor()).unwrap();
                let (got, entries) = counted(|| {
                    let y = ctx()
                        .with_eager_session(&mut CpuEngine::serial(), |s| {
                            if log {
                                s.masked_log_softmax(&input, &mask, axis)
                            } else {
                                s.masked_softmax(&input, &mask, axis)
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
                .from_tensor_concrete_shape(tensor(&case.shape, &x))
                .unwrap();
            let mt = trace
                .from_tensor_concrete_shape(case.mask_tensor())
                .unwrap();
            let y = traced_masked(&xt, &mt, case.axis, log);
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
            assert_eq!(
                ops,
                vec![CoreSemanticOp::Softmax {
                    axis: case.axis,
                    log,
                    masked: true
                }],
                "{what}"
            );
            let (traced, entries) = counted(|| data(&y.run_with(runtime()).unwrap()));
            assert_eq!(entries, 1, "{what}: traced");
            assert_eq!(traced, direct, "{what}: traced");
        }
    }
}

/// The first-order backward pass is one row VJP kernel call in eager and in trace
/// (one more for the traced forward), whatever the mask, and masked entries get an
/// exact zero gradient for non-finite masked inputs and cotangents.
#[test]
fn backward_reaches_the_row_vjp_kernel_once() {
    let mut cases: Vec<(MaskedCase, bool)> = masked_cases()
        .into_iter()
        .map(|case| (case, true))
        .collect();
    for (shape, axis) in self::cases() {
        let mut case = MaskedCase::new(&shape, axis, &shape);
        case.mask.fill(true);
        cases.push((case, false));
    }
    for (case, masked) in cases {
        let x = poisoned(&case, points(case.len(), 0.37));
        let dy = poisoned(&case, points(case.len(), 0.71));
        let axis = case.axis as isize;
        for log in [false, true] {
            let what = format!(
                "shape={:?} axis={axis} mask={:?} masked={masked} log={log}",
                case.shape, case.mask_shape
            );
            let input = ctx().variable_from(tensor(&case.shape, &x)).unwrap();
            let mask = ctx().constant_from(case.mask_tensor()).unwrap();
            let cotangent = ctx().constant_from(tensor(&case.shape, &dy)).unwrap();
            let y = ctx()
                .with_eager_session(&mut CpuEngine::serial(), |s| match (masked, log) {
                    (false, false) => s.softmax(&input, axis),
                    (false, true) => s.log_softmax(&input, axis),
                    (true, false) => s.masked_softmax(&input, &mask, axis),
                    (true, true) => s.masked_log_softmax(&input, &mask, axis),
                })
                .unwrap();
            let (gradient, entries) = counted(|| {
                let g = ctx()
                    .with_eager_session(&mut CpuEngine::serial(), |s| s.vjp(&y, &input, &cotangent))
                    .unwrap();
                value_of(&g)
            });
            assert_eq!(entries, 1, "{what}: eager backward");
            assert_close(&gradient, &case.gradient(&x, &dy, log), 1e-12, &what);
            for (index, kept) in case.full_mask().iter().enumerate() {
                if !kept {
                    assert_eq!(gradient[index].to_bits(), 0, "{what}: [{index}]");
                }
            }

            let trace = TraceContext::new();
            let xt = trace
                .from_tensor_concrete_shape(tensor(&case.shape, &x))
                .unwrap();
            let mt = trace
                .from_tensor_concrete_shape(case.mask_tensor())
                .unwrap();
            let dyt = trace
                .from_tensor_concrete_shape(tensor(&case.shape, &dy))
                .unwrap();
            let y = match (masked, log) {
                (false, false) => xt.softmax(axis).unwrap(),
                (false, true) => xt.log_softmax(axis).unwrap(),
                (true, _) => traced_masked(&xt, &mt, case.axis, log),
            };
            let g = y.vjp(&xt, &dyt).unwrap();
            let (traced, entries) = counted(|| data(&g.run_with(runtime()).unwrap()));
            assert_eq!(entries, 2, "{what}: traced forward and backward");
            assert_eq!(traced, gradient, "{what}: traced");
        }
    }
}

/// Forward mode, forward-over-reverse and reverse-over-reverse of every member of
/// the family, against central differences. The loss `sum(exp(y)^2)` is finite at
/// masked entries of both forms and sends them a nonzero cotangent.
#[test]
fn masked_and_unmasked_higher_derivatives_match_finite_differences() {
    let step = 1e-5;
    for mask_shape in [None, Some(vec![2, 3]), Some(vec![3])] {
        let masked = mask_shape.is_some();
        let mut case = MaskedCase::new(&[2, 3], 1, &mask_shape.unwrap_or(vec![2, 3]));
        if !masked {
            case.mask.fill(true);
        }
        let x = points(6, 0.37);
        let v = points(6, 0.71);
        let shifted = |sign: f64| -> Vec<f64> {
            x.iter().zip(&v).map(|(x, v)| x + sign * step * v).collect()
        };
        let difference = |f: &dyn Fn(&[f64]) -> Vec<f64>| -> Vec<f64> {
            f(&shifted(1.0))
                .iter()
                .zip(&f(&shifted(-1.0)))
                .map(|(p, m)| (p - m) / (2.0 * step))
                .collect()
        };
        for log in [false, true] {
            let what = format!("masked={masked} mask={:?} log={log}", case.mask_shape);
            let trace = TraceContext::new();
            let xt = trace
                .from_tensor_concrete_shape(tensor(&case.shape, &x))
                .unwrap();
            let vt = trace
                .from_tensor_concrete_shape(tensor(&case.shape, &v))
                .unwrap();
            let mt = trace
                .from_tensor_concrete_shape(case.mask_tensor())
                .unwrap();
            let y = match (masked, log) {
                (false, false) => xt.softmax(1).unwrap(),
                (false, true) => xt.log_softmax(1).unwrap(),
                (true, _) => traced_masked(&xt, &mt, 1, log),
            };
            let run = |t: &tenferro_runtime::TracedTensor| data(&t.run_with(runtime()).unwrap());

            let kept = case.full_mask();
            let numeric: Vec<f64> = difference(&|x| case.forward(x, log))
                .into_iter()
                .zip(&kept)
                // -inf - -inf at a masked log-softmax entry.
                .map(|(value, &kept)| if kept { value } else { 0.0 })
                .collect();
            assert_close(&run(&y.jvp(&xt, &vt).unwrap()), &numeric, 1e-8, &what);

            let e = y.exp().unwrap();
            let g = (&e * &e)
                .unwrap()
                .reduce_sum(None)
                .unwrap()
                .grad(&xt)
                .unwrap();
            let analytic = |x: &[f64]| -> Vec<f64> {
                let dy: Vec<f64> = case
                    .forward(x, log)
                    .iter()
                    .map(|y| 2.0 * (2.0 * y).exp())
                    .collect();
                case.gradient(x, &dy, log)
            };
            assert_close(&run(&g), &analytic(&x), 1e-12, &what);
            let hvp = difference(&analytic);
            assert_close(&run(&g.jvp(&xt, &vt).unwrap()), &hvp, 1e-7, &what);
            let reverse = (&g * &vt)
                .unwrap()
                .reduce_sum(None)
                .unwrap()
                .grad(&xt)
                .unwrap();
            assert_close(&run(&reverse), &hvp, 1e-7, &what);
        }
    }
}

/// Mask errors keep their types on the traced and eager surfaces.
#[test]
fn masked_softmax_rejects_a_bad_mask() {
    let x = tensor(&[2, 3], &points(6, 0.37));
    let trace = TraceContext::new();
    let xt = trace
        .from_tensor_concrete_shape(x.duplicate().unwrap())
        .unwrap();
    for (mask, expected) in [
        (tensor(&[2, 3], &[1.0; 6]), "dtype"),
        (
            Tensor::from_vec_col_major(vec![2], vec![true, false]).unwrap(),
            "shape",
        ),
    ] {
        let mt = trace
            .from_tensor_concrete_shape(mask.duplicate().unwrap())
            .unwrap();
        let traced = xt.masked_softmax(&mt, 0).unwrap_err();
        let input = ctx().variable_from(x.duplicate().unwrap()).unwrap();
        let mask = ctx().constant_from(mask).unwrap();
        let eager = ctx()
            .with_eager_session(&mut CpuEngine::serial(), |s| {
                s.masked_softmax(&input, &mask, 0)
            })
            .unwrap_err();
        for message in [traced.to_string(), eager.to_string()] {
            assert!(message.to_lowercase().contains(expected), "{message}");
        }
    }
}
