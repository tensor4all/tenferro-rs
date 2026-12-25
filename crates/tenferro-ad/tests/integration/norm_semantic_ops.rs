//! `layer_norm` / `rms_norm` as one semantic op (#3138 M2, PR2): the trace records
//! one node, the direct API, eager and traced execution reach the CPU `NormRow`
//! kernel once with the same bits, the first-order backward pass reaches one input
//! and one parameter VJP kernel, and every AD rule agrees with a scalar reference
//! and with central differences.

use std::sync::{Arc, OnceLock};

use crate::support::{cpu_runtime, RunTraced};
use tenferro_ad::{EagerRuntime, EagerTensor, TracedTensorAdExt};
use tenferro_cpu::{cpu_norm_row_kernel_count, CpuEngine};
use tenferro_runtime::program::{CoreSemanticOp, SemanticOpRef};
use tenferro_runtime::{CoreOps, DType, Runtime, Tensor, TraceContext, TracedTensor};

/// Longer than the 32 KiB on-chip row of the CPU kernel for `f64`.
const LONG_ROW: usize = 5_000;
const EPS: f64 = 1e-3;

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
    (0..n)
        .map(|i| (i as f64 * step + 0.2).sin() * 3.0)
        .collect()
}

fn run(t: &TracedTensor) -> Vec<f64> {
    data(&t.run_with(runtime()).unwrap())
}

fn counted<R>(f: impl FnOnce() -> R) -> (R, u64) {
    let before = cpu_norm_row_kernel_count();
    let value = f();
    (value, cpu_norm_row_kernel_count() - before)
}

fn value_of(t: &EagerTensor) -> Vec<f64> {
    data(
        &t.runtime()
            .with_eager_session(&mut CpuEngine::serial(), |s| s.duplicate_value(t))
            .unwrap(),
    )
}

fn assert_close(got: &[f64], want: &[f64], tolerance: f64, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}");
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        assert!(
            (g - w).abs() <= tolerance * (1.0 + w.abs()),
            "{what}: index {i}: {g} vs {w}"
        );
    }
}

/// One normalization with the values of its operands.
#[derive(Clone)]
struct Case {
    shape: Vec<usize>,
    axis: usize,
    center: bool,
    x: Vec<f64>,
    weight: Option<Vec<f64>>,
    bias: Option<Vec<f64>>,
}

impl Case {
    fn new(shape: &[usize], axis: usize, center: bool, weight: bool, bias: bool) -> Self {
        let n = shape[axis];
        Self {
            shape: shape.to_vec(),
            axis,
            center,
            x: points(shape.iter().product(), 0.37),
            weight: weight.then(|| points(n, 0.9)),
            bias: bias.then(|| points(n, 1.3)),
        }
    }

    fn name(&self) -> String {
        format!(
            "shape={:?} axis={} center={} weight={} bias={}",
            self.shape,
            self.axis,
            self.center,
            self.weight.is_some(),
            self.bias.is_some()
        )
    }

    fn n(&self) -> usize {
        self.shape[self.axis]
    }

    /// Element indices of every row, in axis order.
    fn rows(&self) -> Vec<Vec<usize>> {
        let inner: usize = self.shape[..self.axis].iter().product();
        let outer: usize = self.shape[self.axis + 1..].iter().product();
        let n = self.n();
        (0..outer)
            .flat_map(|o| {
                (0..inner).map(move |i| (0..n).map(|j| i + inner * (j + n * o)).collect())
            })
            .collect()
    }

    /// The operands present, in node order: `x[, weight][, bias]`.
    fn operands(&self) -> Vec<Vec<f64>> {
        [Some(&self.x), self.weight.as_ref(), self.bias.as_ref()]
            .into_iter()
            .flatten()
            .cloned()
            .collect()
    }

    fn with_operands(&self, operands: &[Vec<f64>]) -> Self {
        let mut next = operands.iter().cloned();
        let mut case = self.clone();
        case.x = next.next().unwrap();
        case.weight = self.weight.as_ref().map(|_| next.next().unwrap());
        case.bias = self.bias.as_ref().map(|_| next.next().unwrap());
        case
    }

    fn operand_shape(&self, index: usize) -> Vec<usize> {
        if index == 0 {
            self.shape.clone()
        } else {
            vec![self.n()]
        }
    }

    /// `(xhat, inv)` of one row.
    fn normalize(&self, row: &[usize]) -> (Vec<f64>, f64) {
        let n = row.len() as f64;
        let mean = if self.center {
            row.iter().map(|&k| self.x[k]).sum::<f64>() / n
        } else {
            0.0
        };
        let square = row.iter().map(|&k| (self.x[k] - mean).powi(2)).sum::<f64>();
        let inv = 1.0 / (square / n + EPS).sqrt();
        (row.iter().map(|&k| (self.x[k] - mean) * inv).collect(), inv)
    }

    fn forward(&self) -> Vec<f64> {
        let mut out = vec![0.0; self.x.len()];
        for row in self.rows() {
            let (xhat, _) = self.normalize(&row);
            for (j, &k) in row.iter().enumerate() {
                let w = self.weight.as_ref().map_or(1.0, |w| w[j]);
                let b = self.bias.as_ref().map_or(0.0, |b| b[j]);
                out[k] = xhat[j] * w + b;
            }
        }
        out
    }

    /// Cotangents of the operands present for the output cotangent `dy`.
    fn backward(&self, dy: &[f64]) -> Vec<Vec<f64>> {
        let n = self.n();
        let mut dx = vec![0.0; self.x.len()];
        let (mut dw, mut db) = (vec![0.0; n], vec![0.0; n]);
        for row in self.rows() {
            let (xhat, inv) = self.normalize(&row);
            let g: Vec<f64> = row
                .iter()
                .enumerate()
                .map(|(j, &k)| dy[k] * self.weight.as_ref().map_or(1.0, |w| w[j]))
                .collect();
            let dot = g.iter().zip(&xhat).map(|(g, h)| g * h).sum::<f64>() / n as f64;
            let corrected: Vec<f64> = g.iter().zip(&xhat).map(|(g, h)| g - h * dot).collect();
            let mean = if self.center {
                corrected.iter().sum::<f64>() / n as f64
            } else {
                0.0
            };
            for (j, &k) in row.iter().enumerate() {
                dx[k] = inv * (corrected[j] - mean);
                dw[j] += dy[k] * xhat[j];
                db[j] += dy[k];
            }
        }
        [
            Some(dx),
            self.weight.as_ref().map(|_| dw),
            self.bias.as_ref().map(|_| db),
        ]
        .into_iter()
        .flatten()
        .collect()
    }

    fn direct(&self, engine: &mut CpuEngine) -> Tensor {
        let x = tensor(&self.shape, &self.x);
        let w = self.weight.as_ref().map(|w| tensor(&[self.n()], w));
        let b = self.bias.as_ref().map(|b| tensor(&[self.n()], b));
        let axis = self.axis as isize;
        if self.center {
            x.layer_norm(axis, w.as_ref(), b.as_ref(), EPS, engine)
        } else {
            x.rms_norm(axis, w.as_ref(), b.as_ref(), EPS, engine)
        }
        .unwrap()
    }

    /// Run eagerly on operands in node order.
    fn eager(&self, operands: &[EagerTensor]) -> EagerTensor {
        let mut params = operands[1..].iter();
        let w = self.weight.as_ref().and_then(|_| params.next());
        let b = self.bias.as_ref().and_then(|_| params.next());
        let axis = self.axis as isize;
        ctx()
            .with_eager_session(&mut CpuEngine::serial(), |s| {
                if self.center {
                    s.layer_norm(&operands[0], axis, w, b, EPS)
                } else {
                    s.rms_norm(&operands[0], axis, w, b, EPS)
                }
            })
            .unwrap()
    }

    /// Trace on operands in node order.
    fn traced(&self, operands: &[TracedTensor]) -> TracedTensor {
        let mut params = operands[1..].iter();
        let w = self.weight.as_ref().and_then(|_| params.next());
        let b = self.bias.as_ref().and_then(|_| params.next());
        let axis = self.axis as isize;
        if self.center {
            operands[0].layer_norm(axis, w, b, EPS)
        } else {
            operands[0].rms_norm(axis, w, b, EPS)
        }
        .unwrap()
    }

    fn trace_operands(&self, trace: &TraceContext) -> Vec<TracedTensor> {
        self.trace_values(trace, &self.operands())
    }

    fn trace_values(&self, trace: &TraceContext, values: &[Vec<f64>]) -> Vec<TracedTensor> {
        values
            .iter()
            .enumerate()
            .map(|(k, v)| {
                trace
                    .from_tensor_concrete_shape(tensor(&self.operand_shape(k), v))
                    .unwrap()
            })
            .collect()
    }

    fn eager_operands(&self, tracked: bool) -> Vec<EagerTensor> {
        self.operands()
            .iter()
            .enumerate()
            .map(|(k, v)| {
                let value = tensor(&self.operand_shape(k), v);
                if tracked {
                    ctx().variable_from(value).unwrap()
                } else {
                    ctx().constant_from(value).unwrap()
                }
            })
            .collect()
    }
}

fn cases(shapes: &[(&[usize], usize)]) -> Vec<Case> {
    let mut cases = Vec::new();
    for &(shape, axis) in shapes {
        for center in [true, false] {
            for (weight, bias) in [(false, false), (true, false), (false, true), (true, true)] {
                cases.push(Case::new(shape, axis, center, weight, bias));
            }
        }
    }
    cases
}

const SHAPES: &[(&[usize], usize)] = &[
    (&[5], 0),
    (&[3, 4], 0),
    (&[3, 4], 1),
    (&[2, 3, 4], 1),
    (&[2, 3, 4], 2),
    (&[LONG_ROW, 2], 0),
    (&[2, LONG_ROW], 1),
];

#[test]
fn every_surface_reaches_the_row_kernel_once_with_the_same_bits() {
    for case in cases(SHAPES) {
        let what = case.name();
        let (direct, entries) = counted(|| data(&case.direct(&mut CpuEngine::serial())));
        assert_eq!(entries, 1, "{what}: direct");
        assert_close(&direct, &case.forward(), 1e-12, &what);

        for tracked in [false, true] {
            let operands = case.eager_operands(tracked);
            let (got, entries) = counted(|| value_of(&case.eager(&operands)));
            assert_eq!(entries, 1, "{what}: eager tracked={tracked}");
            assert_eq!(got, direct, "{what}: eager tracked={tracked}");
        }

        let trace = TraceContext::new();
        let y = case.traced(&case.trace_operands(&trace));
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
            vec![CoreSemanticOp::NormRow {
                axis: case.axis,
                eps: EPS,
                center: case.center,
                weight: case.weight.is_some(),
                bias: case.bias.is_some(),
            }],
            "{what}"
        );
        let (traced, entries) = counted(|| run(&y));
        assert_eq!(entries, 1, "{what}: traced");
        assert_eq!(traced, direct, "{what}: traced");
    }
}

/// The first-order backward pass is one input VJP and, with an active weight, one
/// parameter VJP. A bias alone needs no kernel, and an inactive operand no work.
#[test]
fn backward_reaches_the_row_vjp_kernels_once() {
    for case in cases(SHAPES) {
        let what = case.name();
        let dy = points(case.x.len(), 0.71);
        let want = case.backward(&dy);
        let operands = case.eager_operands(true);
        let y = case.eager(&operands);
        let cotangent = ctx().constant_from(tensor(&case.shape, &dy)).unwrap();
        for (index, operand) in operands.iter().enumerate() {
            let (gradient, entries) = counted(|| {
                let g = ctx()
                    .with_eager_session(&mut CpuEngine::serial(), |s| {
                        s.vjp(&y, operand, &cotangent)
                    })
                    .unwrap();
                value_of(&g)
            });
            assert!(entries <= 2, "{what}: eager backward of operand {index}");
            assert!(index > 0 || entries >= 1, "{what}: eager backward of x");
            assert_close(&gradient, &want[index], 1e-11, &format!("{what}: {index}"));

            let trace = TraceContext::new();
            let traced = case.trace_operands(&trace);
            let dyt = trace
                .from_tensor_concrete_shape(tensor(&case.shape, &dy))
                .unwrap();
            let g = case.traced(&traced).vjp(&traced[index], &dyt).unwrap();
            let (got, entries) = counted(|| run(&g));
            // A traced bias gradient reads nothing of the forward pass.
            let bias = case.bias.is_some() && index == operands.len() - 1;
            assert_eq!(entries, if bias { 0 } else { 2 }, "{what}: traced {index}");
            assert_eq!(got, gradient, "{what}: traced {index}");
        }
    }
}

/// `backward()` accumulates every operand's gradient from one input and one
/// parameter VJP kernel call.
#[test]
fn eager_backward_runs_one_input_and_one_parameter_vjp() {
    for case in cases(&[(&[3, 4], 0), (&[3, 4], 1)]) {
        let what = case.name();
        let operands = case.eager_operands(true);
        let y = case.eager(&operands);
        let (_, entries) = counted(|| {
            ctx()
                .with_eager_session(&mut CpuEngine::serial(), |s| {
                    let loss = s.reduce_sum(&y, None)?;
                    s.backward(&loss)
                })
                .unwrap();
        });
        let want = 1 + u64::from(case.weight.is_some());
        assert_eq!(entries, want, "{what}");
        let gradients = case.backward(&vec![1.0; case.x.len()]);
        for (operand, want) in operands.iter().zip(&gradients) {
            let gradient = operand.grad().unwrap().unwrap();
            let gradient = gradient.to_tensor(&mut CpuEngine::serial()).unwrap();
            assert_close(&data(&gradient), want, 1e-12, &what);
        }
    }
}

/// Forward mode, forward-over-reverse and reverse-over-reverse of `sum(y^3)` in
/// every operand, against central differences of the scalar reference.
#[test]
fn higher_derivatives_match_finite_differences() {
    let step = 1e-5;
    for case in cases(&[(&[4], 0), (&[3, 4], 0), (&[3, 4], 1), (&[2, 3, 2], 1)]) {
        let what = case.name();
        let point = case.operands();
        let direction: Vec<Vec<f64>> = point
            .iter()
            .enumerate()
            .map(|(k, v)| points(v.len(), 0.53 + 0.2 * k as f64))
            .collect();
        // Derivative along operand `k`'s part of the direction.
        let along = |k: usize, f: &dyn Fn(&Case) -> Vec<f64>| -> Vec<f64> {
            let at = |sign: f64| {
                let mut moved = point.clone();
                for (value, v) in moved[k].iter_mut().zip(&direction[k]) {
                    *value += sign * step * v;
                }
                f(&case.with_operands(&moved))
            };
            at(1.0)
                .iter()
                .zip(at(-1.0))
                .map(|(p, m)| (p - m) / (2.0 * step))
                .collect()
        };
        let gradient = |case: &Case| -> Vec<Vec<f64>> {
            let dy: Vec<f64> = case.forward().iter().map(|y| 3.0 * y * y).collect();
            case.backward(&dy)
        };

        let trace = TraceContext::new();
        let operands = case.trace_operands(&trace);
        let vs = case.trace_values(&trace, &direction);
        let y = case.traced(&operands);
        let cube = (&(&y * &y).unwrap() * &y).unwrap();
        let loss = cube.reduce_sum(None).unwrap();
        for (k, v) in vs.iter().enumerate() {
            let jvp = run(&y.jvp(&operands[k], v).unwrap());
            let what = format!("{what}: along {k}");
            assert_close(&jvp, &along(k, &|case| case.forward()), 1e-7, &what);
        }
        for (i, operand) in operands.iter().enumerate() {
            let g = loss.grad(operand).unwrap();
            let what = format!("{what}: gradient {i}");
            assert_close(&run(&g), &gradient(&case)[i], 1e-10, &what);
            for (k, v) in vs.iter().enumerate() {
                let want = along(k, &|case| gradient(case)[i].clone());
                let what = format!("{what} along {k}");
                let forward = run(&g.jvp(&operands[k], v).unwrap());
                assert_close(&forward, &want, 1e-6, &what);
                // The Hessian is symmetric: `d/dk <g_i, v_i> = d/dv_i g_k`.
                let reverse = (&g * &vs[i])
                    .unwrap()
                    .reduce_sum(None)
                    .unwrap()
                    .grad(&operands[k])
                    .unwrap();
                let want = along(i, &|case| gradient(case)[k].clone());
                assert_close(&run(&reverse), &want, 1e-6, &format!("{what} reverse"));
            }
        }
    }
}

/// Eager second derivatives run the recorded fragments, whose nodes have several
/// outputs, and agree with the traced ones.
#[test]
fn eager_second_derivatives_match_the_trace() {
    for case in cases(&[(&[3, 4], 0), (&[3, 4], 1)]) {
        let what = case.name();
        let operands = case.eager_operands(true);
        let y = case.eager(&operands);
        let trace = TraceContext::new();
        let traced = case.trace_operands(&trace);
        let yt = case.traced(&traced);
        let losst = (&(&yt * &yt).unwrap() * &yt)
            .unwrap()
            .reduce_sum(None)
            .unwrap();
        for i in 0..operands.len() {
            let gt = losst.grad(&traced[i]).unwrap();
            let squared = (&gt * &gt).unwrap().reduce_sum(None).unwrap();
            for k in 0..operands.len() {
                let got = ctx()
                    .with_eager_session(&mut CpuEngine::serial(), |s| {
                        let square = s.mul(&y, &y)?;
                        let cube = s.mul(&square, &y)?;
                        let loss = s.reduce_sum(&cube, None)?;
                        let g = s.grad(&loss, &operands[i])?;
                        let square = s.mul(&g, &g)?;
                        let squared = s.reduce_sum(&square, None)?;
                        s.grad(&squared, &operands[k])
                    })
                    .unwrap();
                let want = run(&squared.grad(&traced[k]).unwrap());
                assert_close(&value_of(&got), &want, 1e-9, &format!("{what}: {i} {k}"));
            }
        }
    }
}

/// Layer normalization built from core primitives, so AD differentiates the
/// original primitive graph rather than the fused `NormRow` node.
fn primitive_layer_norm(
    trace: &TraceContext,
    x: &TracedTensor,
    axis: usize,
    eps: f64,
) -> TracedTensor {
    let shape = x.try_concrete_shape().unwrap();
    let n = shape[axis] as f64;
    let keep: Vec<usize> = (0..shape.len()).filter(|&dim| dim != axis).collect();
    let sum = x.reduce_sum(Some(&[axis as isize])).unwrap();
    let mean = (&sum * (1.0 / n)).unwrap();
    let mean = mean.broadcast_in_dim(&shape, &keep).unwrap();
    let centered = x.sub(&mean).unwrap();
    let squares = centered.reduce_sum_squares(Some(&[axis as isize])).unwrap();
    let variance = (&squares * (1.0 / n)).unwrap();
    let eps = trace.full(DType::F64, Vec::<usize>::new(), eps).unwrap();
    let shifted = variance.add(&eps).unwrap();
    let inv = shifted.rsqrt().unwrap();
    let inv = inv.broadcast_in_dim(&shape, &keep).unwrap();
    centered.mul(&inv).unwrap()
}

/// A large-offset row exposes the rounded centered row sum: the fused VJP must
/// center the corrected cotangent, matching the primitive backward pass.
#[test]
fn large_offset_layer_norm_vjp_matches_the_primitive_backward() {
    const EPS: f64 = 1e-5;
    let base = (1_u64 << 52) as f64;
    let xv = vec![base, base + 1.0];
    let dyv = vec![0.0, 1.0];
    let trace = TraceContext::new();
    let x = trace.from_vec_col_major(vec![2], xv.clone()).unwrap();
    let dy = trace.from_vec_col_major(vec![2], dyv.clone()).unwrap();

    let primitive = run(&primitive_layer_norm(&trace, &x, 0, EPS)
        .vjp(&x, &dy)
        .unwrap());
    assert!(primitive[0] < 0.0 && primitive[1] > 0.0, "{primitive:?}");

    let fused_traced = run(&x
        .layer_norm(0, None, None, EPS)
        .unwrap()
        .vjp(&x, &dy)
        .unwrap());
    let xe = ctx().variable_from(tensor(&[2], &xv)).unwrap();
    let ye = ctx()
        .with_eager_session(&mut CpuEngine::serial(), |s| {
            s.layer_norm(&xe, 0, None, None, EPS)
        })
        .unwrap();
    let cotangent = ctx().constant_from(tensor(&[2], &dyv)).unwrap();
    let fused_eager = value_of(
        &ctx()
            .with_eager_session(&mut CpuEngine::serial(), |s| s.vjp(&ye, &xe, &cotangent))
            .unwrap(),
    );

    for (name, got) in [("traced", &fused_traced), ("eager", &fused_eager)] {
        for (i, (&g, &w)) in got.iter().zip(&primitive).enumerate() {
            assert!(
                (g - w).abs() <= 1e-10 * w.abs(),
                "{name} large-offset dx[{i}]: {g} vs primitive {w}"
            );
        }
    }
}

/// A large-offset row also exposes the non-symmetric part of the input VJP in
/// forward mode: the JVP must use the centered transpose form, matching the
/// primitive graph.
#[test]
fn large_offset_layer_norm_jvp_matches_the_primitive_forward() {
    const EPS: f64 = 1e-5;
    let base = (1_u64 << 52) as f64;
    let xv = vec![base, base + 1.0];
    let uv = vec![0.0, 1.0];
    let trace = TraceContext::new();
    let x = trace.from_vec_col_major(vec![2], xv.clone()).unwrap();
    let u = trace.from_vec_col_major(vec![2], uv.clone()).unwrap();

    let primitive = run(&primitive_layer_norm(&trace, &x, 0, EPS)
        .jvp(&x, &u)
        .unwrap());

    let fused_traced = run(&x
        .layer_norm(0, None, None, EPS)
        .unwrap()
        .jvp(&x, &u)
        .unwrap());
    let xe = ctx().variable_from(tensor(&[2], &xv)).unwrap();
    let ye = ctx()
        .with_eager_session(&mut CpuEngine::serial(), |s| {
            s.layer_norm(&xe, 0, None, None, EPS)
        })
        .unwrap();
    let tangent = ctx().constant_from(tensor(&[2], &uv)).unwrap();
    let fused_eager = value_of(
        &ctx()
            .with_eager_session(&mut CpuEngine::serial(), |s| s.jvp(&ye, &xe, &tangent))
            .unwrap(),
    );

    for (name, got) in [("traced", &fused_traced), ("eager", &fused_eager)] {
        for (i, (&g, &w)) in got.iter().zip(&primitive).enumerate() {
            assert!(
                (g - w).abs() <= 1e-10 * w.abs(),
                "{name} large-offset jvp[{i}]: {g} vs primitive {w}"
            );
        }
    }
}

/// The derivative of the VJP in its input is the second-order path: on a
/// large-offset row it must use the centered transpose form and centered
/// xhat-tangent term, matching the primitive graph.
#[test]
fn large_offset_layer_norm_jvp_of_vjp_matches_the_primitive() {
    const EPS: f64 = 1e-5;
    let base = (1_u64 << 52) as f64;
    let xv = vec![base, base + 1.0];
    let dyv = vec![0.0, 1.0];
    let uv = vec![0.0, 1.0];
    let trace = TraceContext::new();
    let x = trace.from_vec_col_major(vec![2], xv.clone()).unwrap();
    let dy = trace.from_vec_col_major(vec![2], dyv.clone()).unwrap();
    let u = trace.from_vec_col_major(vec![2], uv.clone()).unwrap();

    let primitive = run(&primitive_layer_norm(&trace, &x, 0, EPS)
        .vjp(&x, &dy)
        .unwrap()
        .jvp(&x, &u)
        .unwrap());

    let fused_traced = run(&x
        .layer_norm(0, None, None, EPS)
        .unwrap()
        .vjp(&x, &dy)
        .unwrap()
        .jvp(&x, &u)
        .unwrap());
    let xe = ctx().variable_from(tensor(&[2], &xv)).unwrap();
    let ye = ctx()
        .with_eager_session(&mut CpuEngine::serial(), |s| {
            s.layer_norm(&xe, 0, None, None, EPS)
        })
        .unwrap();
    let cotangent = ctx().constant_from(tensor(&[2], &dyv)).unwrap();
    let tangent = ctx().constant_from(tensor(&[2], &uv)).unwrap();
    let fused_eager = value_of(
        &ctx()
            .with_eager_session(&mut CpuEngine::serial(), |s| {
                let g = s.vjp(&ye, &xe, &cotangent)?;
                s.jvp(&g, &xe, &tangent)
            })
            .unwrap(),
    );

    for (name, got) in [("traced", &fused_traced), ("eager", &fused_eager)] {
        for (i, (&g, &w)) in got.iter().zip(&primitive).enumerate() {
            assert!(
                (g - w).abs() <= 1e-10 * w.abs(),
                "{name} large-offset jvp-of-vjp[{i}]: {g} vs primitive {w}"
            );
        }
    }
}

/// A constant row has zero variance: it normalizes to the bias, and its gradient is
/// finite.
#[test]
fn a_zero_variance_row_has_a_finite_gradient() {
    let mut case = Case::new(&[3, 2], 0, true, true, true);
    case.x[3..].fill(1.5);
    let operands = case.eager_operands(true);
    let y = case.eager(&operands);
    let bias = case.bias.clone().unwrap();
    assert_eq!(&value_of(&y)[3..], bias.as_slice());
    let dy = points(6, 0.71);
    let cotangent = ctx().constant_from(tensor(&[3, 2], &dy)).unwrap();
    let g = ctx()
        .with_eager_session(&mut CpuEngine::serial(), |s| {
            s.vjp(&y, &operands[0], &cotangent)
        })
        .unwrap();
    assert_close(
        &value_of(&g),
        &case.backward(&dy)[0],
        1e-12,
        "zero variance",
    );
}

/// Eager checks the runtime, then the dtype, then the axis, then `eps`.
#[test]
fn eager_norms_validate_runtime_then_dtype_then_axis_then_eps() {
    let ints = || Tensor::from_vec_col_major(vec![2], vec![1_i32, 2]).unwrap();
    let foreign = EagerRuntime::new().unwrap().constant_from(ints()).unwrap();
    let ints = ctx().constant_from(ints()).unwrap();
    let floats = ctx().variable_from(tensor(&[2], &[1.0, 3.0])).unwrap();
    for center in [true, false] {
        let call = |x: &EagerTensor, axis: isize, eps: f64| {
            ctx()
                .with_eager_session(&mut CpuEngine::serial(), |s| {
                    if center {
                        s.layer_norm(x, axis, None, None, eps)
                    } else {
                        s.rms_norm(x, axis, None, None, eps)
                    }
                })
                .unwrap_err()
                .to_string()
        };
        let runtime = call(&foreign, 7, -1.0);
        assert!(runtime.contains("context"), "{runtime}");
        let dtype = call(&ints, 7, -1.0);
        assert!(dtype.contains("I32"), "{dtype}");
        let axis = call(&floats, 7, -1.0);
        assert!(axis.contains("axis"), "{axis}");
        let eps = call(&floats, 0, -1.0);
        assert!(eps.contains("eps"), "{eps}");
    }
}
