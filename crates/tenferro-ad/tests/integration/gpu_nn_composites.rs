#![cfg(feature = "cuda")]

//! CPU/CUDA parity of the composite operations and `erf` (#2010 PR-B1):
//! values and gradients on the eager, traced and concrete-session surfaces,
//! including the softmax edge-case policy.
//!
//! Run with: cargo test --features cuda -- --ignored

use std::sync::Arc;
use tenferro_runtime::ExecutionEngine;

use tenferro_ad::{EagerRuntime, EagerSession, EagerTensor};
use tenferro_gpu::cuda::{
    cuda_runtime_engine_registration, download_tensor, gpu_available, upload_tensor, CudaDeviceId,
    CudaEngine,
};
use tenferro_runtime::{
    CoreOps, DType, GraphCompiler, Runtime, Tensor, TensorRead, TraceContext, TracedTensor,
};

fn cuda_engine() -> CudaEngine {
    CudaEngine::open(CudaDeviceId::from_ordinal(0)).unwrap()
}

fn download(engine: &mut dyn ExecutionEngine, tensor: &Tensor) -> Tensor {
    engine
        .download_to_host(TensorRead::from_tensor(tensor))
        .unwrap()
}

fn host_f64(tensor: &Tensor, expected: DType) -> Vec<f64> {
    assert_eq!(
        tensor.dtype(),
        expected,
        "unexpected dtype {:?}, expected {expected:?}",
        tensor.dtype()
    );
    match expected {
        DType::F64 => tensor.as_slice::<f64>().unwrap().to_vec(),
        DType::F32 => tensor
            .as_slice::<f32>()
            .unwrap()
            .iter()
            .map(|&v| f64::from(v))
            .collect(),
        other => panic!("unexpected dtype {other:?}"),
    }
}

/// Elementwise parity: NaN/inf classes match exactly; finite values within
/// `rtol` (relative to `max(|cpu|, scale)`).
fn assert_parity(cuda: &[f64], cpu: &[f64], rtol: f64, scale: f64, what: &str) {
    assert_eq!(cuda.len(), cpu.len(), "{what}: length");
    for (index, (&g, &c)) in cuda.iter().zip(cpu).enumerate() {
        if c.is_nan() {
            assert!(g.is_nan(), "{what}[{index}]: cpu NaN, cuda {g}");
        } else if c.is_infinite() {
            assert_eq!(g, c, "{what}[{index}]");
        } else {
            let tol = rtol * c.abs().max(scale);
            assert!(
                (g - c).abs() <= tol,
                "{what}[{index}]: cuda {g}, cpu {c}, tol {tol}"
            );
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum Op {
    Erf,
    Sigmoid,
    Silu,
    Softplus,
    Gelu,
    GeluTanh,
    ReduceMean,
    Softmax,
    LogSoftmax,
    MaskedSoftmax,
    MaskedLogSoftmax,
    LayerNorm,
    RmsNorm,
    TakeRows,
    TakeColumns,
}

const OPS: [Op; 15] = [
    Op::Erf,
    Op::Sigmoid,
    Op::Silu,
    Op::Softplus,
    Op::Gelu,
    Op::GeluTanh,
    Op::ReduceMean,
    Op::Softmax,
    Op::LogSoftmax,
    Op::MaskedSoftmax,
    Op::MaskedLogSoftmax,
    Op::LayerNorm,
    Op::RmsNorm,
    Op::TakeRows,
    Op::TakeColumns,
];

/// Shared inputs: x is [4, 3, 2] (rows, columns, batch).
struct Inputs {
    x: Tensor,
    mask: Tensor,
    weight: Tensor,
    bias: Tensor,
    rows: Tensor,
    columns: Tensor,
}

fn x_values() -> Vec<f64> {
    vec![
        -1000.0, -20.0, -1.5, -0.25, 0.0, 0.3, 1.0, 2.5, 20.0, 1000.0, -0.0, 0.75, //
        3.0, -3.0, 0.125, 7.5, -7.5, 1e-3, -1e-3, 4.0, -4.0, 0.5, 0.5, 0.5,
    ]
}

fn inputs(dtype: DType) -> Inputs {
    let x = x_values();
    let x = match dtype {
        DType::F64 => Tensor::from_vec_col_major(vec![4, 3, 2], x).unwrap(),
        _ => Tensor::from_vec_col_major(
            vec![4, 3, 2],
            x.iter().map(|&v| v as f32).collect::<Vec<_>>(),
        )
        .unwrap(),
    };
    let real = |values: Vec<f64>| match dtype {
        DType::F64 => Tensor::from_vec_col_major(vec![values.len()], values).unwrap(),
        _ => Tensor::from_vec_col_major(
            vec![values.len()],
            values.iter().map(|&v| v as f32).collect::<Vec<_>>(),
        )
        .unwrap(),
    };
    // Column 1 of batch 0 is fully masked; the rest is partially masked.
    let mut mask = vec![true; 24];
    for row in 0..4 {
        mask[row + 4] = false;
    }
    mask[1] = false;
    mask[14] = false;
    Inputs {
        x,
        mask: Tensor::from_vec_col_major(vec![4, 3, 2], mask).unwrap(),
        weight: real(vec![1.5, -0.5, 2.0, 0.25]),
        bias: real(vec![0.1, 0.2, -0.3, 0.4]),
        rows: Tensor::from_vec_col_major(vec![3, 1, 2], vec![3_i64, 0, 0, 1, 1, 2]).unwrap(),
        columns: Tensor::from_vec_col_major(vec![1, 4, 2], vec![2_i32, 0, 1, 1, 0, 0, 2, 1])
            .unwrap(),
    }
}

fn eager_op(
    s: &mut EagerSession<'_>,
    op: Op,
    x: &EagerTensor,
    host: &Inputs,
) -> tenferro_ad::Result<EagerTensor> {
    match op {
        Op::Erf => s.erf(x),
        Op::Sigmoid => s.sigmoid(x),
        Op::Silu => s.silu(x),
        Op::Softplus => s.softplus(x),
        Op::Gelu => s.gelu(x),
        Op::GeluTanh => s.gelu_tanh(x),
        Op::ReduceMean => s.reduce_mean(x, Some(&[0, 2])),
        Op::Softmax => s.softmax(x, 0),
        Op::LogSoftmax => s.log_softmax(x, 1),
        Op::MaskedSoftmax | Op::MaskedLogSoftmax => {
            let mask = s.constant_from_host(host.mask.duplicate()?)?;
            if matches!(op, Op::MaskedSoftmax) {
                s.masked_softmax(x, &mask, 0)
            } else {
                s.masked_log_softmax(x, &mask, 0)
            }
        }
        Op::LayerNorm | Op::RmsNorm => {
            let w = s.constant_from_host(host.weight.duplicate()?)?;
            let b = s.constant_from_host(host.bias.duplicate()?)?;
            if matches!(op, Op::LayerNorm) {
                s.layer_norm(x, 0, Some(&w), Some(&b), 1e-5)
            } else {
                s.rms_norm(x, 0, Some(&w), Some(&b), 1e-5)
            }
        }
        Op::TakeRows => {
            let idx = s.constant_from_host(host.rows.duplicate()?)?;
            s.take_along_axis(x, &idx, 0)
        }
        Op::TakeColumns => {
            let idx = s.constant_from_host(host.columns.duplicate()?)?;
            s.take_along_axis(x, &idx, 1)
        }
    }
}

/// Run `op` eagerly on `ctx`; return the value and the gradient of
/// `sum(finite(y) * w)` with respect to x (non-finite outputs get weight 0).
fn eager_value_and_grad(
    ctx: &Arc<EagerRuntime>,
    engine: &mut dyn ExecutionEngine,
    op: Op,
    host: &Inputs,
) -> (Vec<f64>, Vec<f64>) {
    let x = ctx
        .with_eager_session(&mut *engine, |s| s.constant_from_host(host.x.duplicate()?))
        .unwrap();
    let x = x
        .runtime()
        .with_eager_session(&mut *engine, |s| s.duplicate_value(&x))
        .unwrap();
    let x = ctx
        .with_eager_session(&mut *engine, |s| s.variable_from(x))
        .unwrap();
    let y = ctx
        .with_eager_session(&mut *engine, |s| eager_op(s, op, &x, host))
        .unwrap_or_else(|err| panic!("{op:?} {:?}: {err:?}", host.x.dtype()));
    let value = {
        let t = y
            .runtime()
            .with_eager_session(&mut *engine, |s| s.duplicate_value(&y))
            .unwrap();
        host_f64(&download(&mut *engine, &t), host.x.dtype())
    };
    let weights: Vec<f64> = value
        .iter()
        .enumerate()
        .map(|(i, v)| {
            if v.is_finite() {
                0.5 + (i % 5) as f64 * 0.25
            } else {
                0.0
            }
        })
        .collect();
    let shape = y.shape().to_vec();
    let cotangent = match y.dtype() {
        DType::F64 => Tensor::from_vec_col_major(shape, weights).unwrap(),
        _ => {
            Tensor::from_vec_col_major(shape, weights.iter().map(|&v| v as f32).collect::<Vec<_>>())
                .unwrap()
        }
    };
    let cotangent = ctx
        .with_eager_session(&mut *engine, |s| s.constant_from_host(cotangent))
        .unwrap();
    let grad = ctx
        .with_eager_session(&mut *engine, |s| s.vjp(&y, &x, &cotangent))
        .unwrap();
    let grad = {
        let t = grad
            .runtime()
            .with_eager_session(&mut *engine, |s| s.duplicate_value(&grad))
            .unwrap();
        host_f64(&download(&mut *engine, &t), host.x.dtype())
    };
    (value, grad)
}

/// Absolute floor of the parity tolerance. `x/2 * (1 + erf(x/sqrt(2)))` and
/// similar forms cancel in the negative tail, so an F32 ulp difference of
/// `erf` near -1 is a relative difference of ~1e-5 in a small result; the
/// inputs are O(1), so F32 parity is checked against an O(1) scale.
fn scale(dtype: DType) -> f64 {
    if dtype == DType::F64 {
        1e-6
    } else {
        1.0
    }
}

fn tolerance(dtype: DType) -> f64 {
    if dtype == DType::F64 {
        1e-12
    } else {
        2e-5
    }
}

#[test]
#[ignore = "requires CUDA 12.8+ GPU"]
fn test_gpu_composites_eager_values_and_gradients_match_cpu() {
    assert!(gpu_available(), "CUDA test requires an available device");
    let cpu = EagerRuntime::new().unwrap();
    let gpu = EagerRuntime::new().unwrap();
    let mut cpu_engine = tenferro_cpu::CpuEngine::serial();
    let mut gpu_engine = cuda_engine();
    for dtype in [DType::F64, DType::F32] {
        let host = inputs(dtype);
        for op in OPS {
            let (cpu_value, cpu_grad) = eager_value_and_grad(&cpu, &mut cpu_engine, op, &host);
            let (gpu_value, gpu_grad) = eager_value_and_grad(&gpu, &mut gpu_engine, op, &host);
            let tol = tolerance(dtype);
            assert_parity(
                &gpu_value,
                &cpu_value,
                tol,
                scale(dtype),
                &format!("{op:?} {dtype:?} value"),
            );
            // LayerNorm's VJP cancels O(1) terms to ~1e-7; only that F64
            // gradient keeps the wider 5e-4 floor.
            let grad_scale = if dtype == DType::F64 && matches!(op, Op::LayerNorm) {
                5e-4
            } else {
                scale(dtype)
            };
            assert_parity(
                &gpu_grad,
                &cpu_grad,
                tol,
                grad_scale,
                &format!("{op:?} {dtype:?} grad"),
            );
            assert!(
                gpu_grad.iter().all(|g| g.is_finite()),
                "{op:?} {dtype:?}: {gpu_grad:?}"
            );
        }
        // The fully masked column (batch 0, column 1) is 0 / -inf with a zero gradient.
        for op in [Op::MaskedSoftmax, Op::MaskedLogSoftmax] {
            let (value, grad) = eager_value_and_grad(&gpu, &mut gpu_engine, op, &host);
            let fill = if matches!(op, Op::MaskedSoftmax) {
                0.0
            } else {
                f64::NEG_INFINITY
            };
            assert_eq!(&value[4..8], &[fill; 4], "{op:?} {dtype:?}");
            assert_eq!(&grad[4..8], &[0.0; 4], "{op:?} {dtype:?}");
        }
    }
}

#[test]
#[ignore = "requires CUDA 12.8+ GPU"]
fn test_gpu_softmax_nan_and_infinity_policy_matches_cpu() {
    assert!(gpu_available(), "CUDA test requires an available device");
    let cpu = EagerRuntime::new().unwrap();
    let gpu = EagerRuntime::new().unwrap();
    let mut cpu_engine = tenferro_cpu::CpuEngine::serial();
    let mut gpu_engine = cuda_engine();
    // Columns: [NaN, 1, 2], [1, +inf, 3], [-inf, -inf, -inf], [0, -inf, 1].
    let x = Tensor::from_vec_col_major(
        vec![3, 4],
        vec![
            f64::NAN,
            1.0,
            2.0,
            1.0,
            f64::INFINITY,
            3.0,
            f64::NEG_INFINITY,
            f64::NEG_INFINITY,
            f64::NEG_INFINITY,
            0.0,
            f64::NEG_INFINITY,
            1.0,
        ],
    )
    .unwrap();
    for log in [false, true] {
        let run = |ctx: &Arc<EagerRuntime>, engine: &mut dyn ExecutionEngine| {
            let y = ctx
                .with_eager_session(&mut *engine, |s| {
                    let x = s.constant_from_host(x.duplicate()?)?;
                    if log {
                        s.log_softmax(&x, 0)
                    } else {
                        s.softmax(&x, 0)
                    }
                })
                .unwrap();
            {
                let t = y
                    .runtime()
                    .with_eager_session(&mut *engine, |s| s.duplicate_value(&y))
                    .unwrap();
                host_f64(&download(&mut *engine, &t), DType::F64)
            }
        };
        let cpu_value = run(&cpu, &mut cpu_engine);
        let gpu_value = run(&gpu, &mut gpu_engine);
        assert_parity(&gpu_value, &cpu_value, 1e-13, 1e-6, &format!("log={log}"));
        assert!(cpu_value[..6].iter().all(|v| v.is_nan()));
        let fill = if log { f64::NEG_INFINITY } else { 0.0 };
        assert_eq!(&gpu_value[6..9], &[fill; 3]);
    }
}

fn cuda_runtime(engine: &CudaEngine) -> Runtime {
    let mut builder = Runtime::builder();
    builder
        .register_engine(cuda_runtime_engine_registration(engine).unwrap())
        .unwrap();
    builder.build().unwrap()
}

fn cpu_runtime() -> Runtime {
    crate::support::cpu_runtime()
}

/// Build `op` over placeholder inputs; returns the output and its placeholders.
fn traced_op(
    trace: &TraceContext,
    op: Op,
    host: &Inputs,
) -> (TracedTensor, Vec<(TracedTensor, Tensor)>) {
    let x = trace
        .input_concrete_shape(host.x.dtype(), host.x.shape())
        .unwrap();
    let mut bindings = vec![(x.clone(), host.x.duplicate().unwrap())];
    let mut placeholder = |tensor: &Tensor| {
        let p = trace
            .input_concrete_shape(tensor.dtype(), tensor.shape())
            .unwrap();
        bindings.push((p.clone(), tensor.duplicate().unwrap()));
        p
    };
    let y = match op {
        Op::Erf => x.erf(),
        Op::Sigmoid => x.sigmoid(),
        Op::Silu => x.silu(),
        Op::Softplus => x.softplus(),
        Op::Gelu => x.gelu(),
        Op::GeluTanh => x.gelu_tanh(),
        Op::ReduceMean => x.reduce_mean(Some(&[0, 2])),
        Op::Softmax => x.softmax(0),
        Op::LogSoftmax => x.log_softmax(1),
        Op::MaskedSoftmax => x.masked_softmax(&placeholder(&host.mask), 0),
        Op::MaskedLogSoftmax => x.masked_log_softmax(&placeholder(&host.mask), 0),
        Op::LayerNorm => {
            let w = placeholder(&host.weight);
            let b = placeholder(&host.bias);
            x.layer_norm(0, Some(&w), Some(&b), 1e-5)
        }
        Op::RmsNorm => {
            let w = placeholder(&host.weight);
            let b = placeholder(&host.bias);
            x.rms_norm(0, Some(&w), Some(&b), 1e-5)
        }
        Op::TakeRows => x.take_along_axis(&placeholder(&host.rows), 0),
        Op::TakeColumns => x.take_along_axis(&placeholder(&host.columns), 1),
    }
    .unwrap();
    (y, bindings)
}

fn run_traced(
    runtime: &Runtime,
    engine: &mut dyn ExecutionEngine,
    y: &TracedTensor,
    bindings: &[(TracedTensor, Tensor)],
) -> Tensor {
    let declared: Vec<&TracedTensor> = bindings.iter().map(|(p, _)| p).collect();
    let program = GraphCompiler::new().compile(&[y], &declared).unwrap();
    let inputs: Vec<&Tensor> = bindings.iter().map(|(_, t)| t).collect();
    let mut outputs = crate::support::run_on(engine, runtime, &program, &inputs).unwrap();
    outputs.pop().unwrap()
}

/// The traced surface on CUDA, including fused elementwise regions that
/// contain `erf`, agrees with the CPU runtime.
#[test]
#[ignore = "requires CUDA 12.8+ GPU"]
fn test_gpu_composites_traced_values_match_cpu() {
    let trace = TraceContext::new();
    assert!(gpu_available(), "CUDA test requires an available device");
    let mut backend = cuda_engine();
    let gpu = cuda_runtime(&backend);
    let cpu = cpu_runtime();
    let mut cpu_engine = tenferro_cpu::CpuEngine::serial();
    for dtype in [DType::F64, DType::F32] {
        let host = inputs(dtype);
        for op in OPS {
            let (y, bindings) = traced_op(&trace, op, &host);
            let cpu_value = host_f64(&run_traced(&cpu, &mut cpu_engine, &y, &bindings), dtype);
            let device_bindings: Vec<(TracedTensor, Tensor)> = bindings
                .iter()
                .map(|(p, t)| (p.clone(), upload_tensor(backend.runtime(), t).unwrap()))
                .collect();
            let out = run_traced(&gpu, &mut backend, &y, &device_bindings);
            let gpu_value = host_f64(&download_tensor(backend.runtime(), &out).unwrap(), dtype);
            assert_parity(
                &gpu_value,
                &cpu_value,
                tolerance(dtype),
                scale(dtype),
                &format!("traced {op:?} {dtype:?}"),
            );
        }
    }
}

#[test]
#[ignore = "requires CUDA 12.8+ GPU"]
fn test_gpu_composites_concrete_session_matches_cpu() {
    assert!(gpu_available(), "CUDA test requires an available device");
    let mut gpu = cuda_engine();
    let mut cpu = tenferro_cpu::CpuEngine::serial();
    let host = inputs(DType::F64);
    let device = |t: &Tensor| upload_tensor(gpu.runtime(), t).unwrap();
    let (x, mask, w, b, rows) = (
        device(&host.x),
        device(&host.mask),
        device(&host.weight),
        device(&host.bias),
        device(&host.rows),
    );
    type SessionFn<'a> = Box<
        dyn Fn(
                &Tensor,
                &Tensor,
                &Tensor,
                &Tensor,
                &Tensor,
                &mut dyn tenferro_tensor::Engine,
            ) -> tenferro_tensor::Result<Tensor>
            + Send
            + Sync
            + 'a,
    >;
    let cases: Vec<(&str, SessionFn<'_>)> = vec![
        ("erf", Box::new(|x, _, _, _, _, s| x.erf(s))),
        ("sigmoid", Box::new(|x, _, _, _, _, s| x.sigmoid(s))),
        ("softplus", Box::new(|x, _, _, _, _, s| x.softplus(s))),
        ("gelu", Box::new(|x, _, _, _, _, s| x.gelu(s))),
        (
            "reduce_mean",
            Box::new(|x, _, _, _, _, s| x.reduce_mean(None, s)),
        ),
        (
            "masked_log_softmax",
            Box::new(|x, m, _, _, _, s| x.masked_log_softmax(m, 0, s)),
        ),
        (
            "layer_norm",
            Box::new(|x, _, w, b, _, s| x.layer_norm(0, Some(w), Some(b), 1e-5, s)),
        ),
        (
            "rms_norm",
            Box::new(|x, _, w, _, _, s| x.rms_norm(0, Some(w), None, 1e-5, s)),
        ),
        (
            "take_along_axis",
            Box::new(|x, _, _, _, i, s| x.take_along_axis(i, 0, s)),
        ),
    ];
    for (name, f) in cases {
        let expected = {
            let s: &mut dyn tenferro_tensor::Engine = &mut cpu;
            f(&host.x, &host.mask, &host.weight, &host.bias, &host.rows, s)
        }
        .unwrap();
        let out = {
            let s: &mut dyn tenferro_tensor::Engine = &mut gpu;
            f(&x, &mask, &w, &b, &rows, s)
        }
        .unwrap();
        let out = download_tensor(gpu.runtime(), &out).unwrap();
        let dtype = host.x.dtype();
        assert_parity(
            &host_f64(&out, dtype),
            &host_f64(&expected, dtype),
            1e-12,
            1e-6,
            name,
        );
    }
}

/// Softplus boundary values in `dtype`'s own range: both signs of zero, the
/// finite extremes, the smallest normal and subnormal magnitudes, inputs whose
/// tail `log1p(exp(-|x|))` is a nonzero subnormal or underflows to zero, and the
/// non-finite classes, followed by a ramp long enough to span several launch
/// blocks with a partial last one.
fn softplus_boundary_host(dtype: DType) -> Tensor {
    let ramp = 4096 + 17;
    let ramp = (0..ramp).map(|i| -60.0 + 120.0 * i as f64 / (ramp - 1) as f64);
    match dtype {
        DType::F64 => {
            let mut values = vec![
                -1000.0,
                -745.5,
                -744.0, // exp(-744) is subnormal: a nonzero subnormal tail
                -708.0,
                -40.0,
                -1.5,
                -1e-3,
                -0.0,
                0.0,
                1e-3,
                1.5,
                40.0,
                744.0,
                745.5,
                1000.0,
                f64::MAX,
                -f64::MAX,
                f64::MIN_POSITIVE,
                -f64::MIN_POSITIVE,
                5e-324,
                -5e-324,
                f64::INFINITY,
                f64::NEG_INFINITY,
                f64::NAN,
                -f64::NAN,
            ];
            values.extend(ramp);
            Tensor::from_vec_col_major(vec![values.len()], values).unwrap()
        }
        DType::F32 => {
            let mut values = vec![
                -1000.0_f32,
                -104.0,
                -100.0, // exp(-100) is subnormal in f32: a nonzero subnormal tail
                -88.0,
                -40.0,
                -1.5,
                -1e-3,
                -0.0,
                0.0,
                1e-3,
                1.5,
                40.0,
                88.0,
                100.0,
                1000.0,
                f32::MAX,
                -f32::MAX,
                f32::MIN_POSITIVE,
                -f32::MIN_POSITIVE,
                1e-45,
                -1e-45,
                f32::INFINITY,
                f32::NEG_INFINITY,
                f32::NAN,
                -f32::NAN,
            ];
            values.extend(ramp.map(|v| v as f32));
            Tensor::from_vec_col_major(vec![values.len()], values).unwrap()
        }
        other => panic!("unexpected dtype {other:?}"),
    }
}

/// Bitwise equality, with every NaN treated as one class: the composite and a
/// fused kernel may disagree on a NaN's sign or payload, never on whether the
/// result is NaN.
fn assert_same_bits(actual: &Tensor, expected: &Tensor, what: &str) {
    assert_eq!(actual.dtype(), expected.dtype(), "{what}: dtype");
    assert_eq!(actual.shape(), expected.shape(), "{what}: shape");
    let pairs: Vec<(u64, u64, bool, bool)> = match actual.dtype() {
        DType::F64 => actual
            .as_slice::<f64>()
            .unwrap()
            .iter()
            .zip(expected.as_slice::<f64>().unwrap())
            .map(|(a, e)| (a.to_bits(), e.to_bits(), a.is_nan(), e.is_nan()))
            .collect(),
        DType::F32 => actual
            .as_slice::<f32>()
            .unwrap()
            .iter()
            .zip(expected.as_slice::<f32>().unwrap())
            .map(|(a, e)| {
                (
                    u64::from(a.to_bits()),
                    u64::from(e.to_bits()),
                    a.is_nan(),
                    e.is_nan(),
                )
            })
            .collect(),
        other => panic!("unexpected dtype {other:?}"),
    };
    for (index, (a, e, a_nan, e_nan)) in pairs.into_iter().enumerate() {
        if e_nan {
            assert!(a_nan, "{what}[{index}]: composite NaN, got bits {a:#x}");
        } else {
            assert_eq!(a, e, "{what}[{index}]: bits {a:#x} vs composite {e:#x}");
        }
    }
}

/// The shared composite formulation of `op` (`tenferro_runtime::composite`), evaluated op by
/// op through untracked eager primitives on `gpu`: the reference the activation kernel must
/// reproduce bit for bit. The activations themselves are single semantic ops on every
/// surface, so the composite is spelled out here instead of reached through one.
fn composite_activation_reference(
    gpu: &mut CudaEngine,
    op: tenferro_tensor::ActivationOp,
    host: &Tensor,
) -> Tensor {
    use tenferro_runtime::CompareDir;
    use tenferro_tensor::ActivationOp;

    let ctx = EagerRuntime::new().unwrap();
    let operand = upload_tensor(gpu.runtime(), host).unwrap();
    let dtype = host.dtype();
    let shape = host.shape().to_vec();
    let engine: &mut dyn ExecutionEngine = &mut *gpu;
    let y = ctx
        .with_eager_session(&mut *engine, |s| {
            let x = s.constant_from(operand)?;
            let one = s.full(dtype, shape.clone(), 1.0)?;
            // `(x > 0, -|x|)` as the composite writes it: `x > -x`, `select(x > -x, -x, x)`.
            let positive_and_neg_abs = |s: &mut EagerSession<'_>| -> tenferro_ad::Result<_> {
                let negated = s.neg(&x)?;
                let positive = s.compare(&x, &negated, CompareDir::Gt)?;
                let neg_abs = s.select(&positive, &negated, &x)?;
                Ok((positive, neg_abs))
            };
            let sigmoid = |s: &mut EagerSession<'_>| -> tenferro_ad::Result<EagerTensor> {
                let (positive, neg_abs) = positive_and_neg_abs(s)?;
                let e = s.exp(&neg_abs)?;
                let numerator = s.select(&positive, &one, &e)?;
                let denominator = s.add(&one, &e)?;
                s.div(&numerator, &denominator)
            };
            match op {
                ActivationOp::Sigmoid => sigmoid(s),
                ActivationOp::Silu => {
                    let gate = sigmoid(s)?;
                    s.mul(&x, &gate)
                }
                ActivationOp::Softplus => {
                    let (positive, neg_abs) = positive_and_neg_abs(s)?;
                    let e = s.exp(&neg_abs)?;
                    let tail = s.log1p(&e)?;
                    let shifted = s.add(&x, &tail)?;
                    s.select(&positive, &shifted, &tail)
                }
                ActivationOp::Gelu => {
                    let scaled = s.scale_real(&x, std::f64::consts::FRAC_1_SQRT_2)?;
                    let erf = s.erf(&scaled)?;
                    let gate = s.add(&one, &erf)?;
                    let gated = s.mul(&x, &gate)?;
                    s.scale_real(&gated, 0.5)
                }
                ActivationOp::GeluTanh => {
                    let square = s.mul(&x, &x)?;
                    let cube = s.mul(&square, &x)?;
                    let cube_term = s.scale_real(&cube, 0.044_715)?;
                    let polynomial = s.add(&x, &cube_term)?;
                    let inner = s.scale_real(
                        &polynomial,
                        std::f64::consts::FRAC_2_SQRT_PI * std::f64::consts::FRAC_1_SQRT_2,
                    )?;
                    let tanh = s.tanh(&inner)?;
                    let gate = s.add(&one, &tanh)?;
                    let gated = s.mul(&x, &gate)?;
                    s.scale_real(&gated, 0.5)
                }
            }
        })
        .unwrap();
    let y = y
        .runtime()
        .with_eager_session(&mut *engine, |s| s.duplicate_value(&y))
        .unwrap();
    download(engine, &y)
}

/// #2530: CUDA softplus runs the backend's activation kernel on the concrete
/// and eager surfaces, as one launch, and reproduces the shared composite
/// formulation bit for bit at the boundary values.
///
/// The composite reference is spelled out op by op on the same engine
/// ([`composite_activation_reference`]).
#[test]
#[ignore = "requires CUDA 12.8+ GPU"]
fn test_gpu_softplus_is_one_fused_launch_matching_the_composite() {
    use tenferro_tensor::{ActivationOp, TensorAnalytic as _};
    assert!(gpu_available(), "CUDA test requires an available device");
    let mut gpu = cuda_engine();
    // Kernel launches the runtime admitted; the completion counter below counts waits,
    // which several launches followed by one wait would also satisfy.
    let launches = |gpu: &CudaEngine| {
        gpu.runtime()
            .stats()
            .expect("runtime stats")
            .retirement
            .launches
    };
    for dtype in [DType::F64, DType::F32] {
        let host = softplus_boundary_host(dtype);
        let x = upload_tensor(gpu.runtime(), &host).unwrap();

        // The composite formulation, spelled out op by op.
        let composite = composite_activation_reference(&mut gpu, ActivationOp::Softplus, &host);
        let ctx = EagerRuntime::new().unwrap();

        // The backend hook itself must accept the op.
        let fused = gpu
            .activation_read(ActivationOp::Softplus, TensorRead::from_tensor(&x))
            .unwrap();
        let fused = download_tensor(gpu.runtime(), &fused).unwrap();
        assert_same_bits(&fused, &composite, &format!("hook {dtype:?}"));

        // Concrete surface: one kernel launch and no stream drain of its own; the host observes it
        // at its own barrier.
        let (before, waits) = (launches(&gpu), gpu.runtime().stream_waits());
        let direct = {
            let s: &mut dyn tenferro_tensor::Engine = &mut gpu;
            x.softplus(s).unwrap()
        };
        assert_eq!(
            launches(&gpu) - before,
            1,
            "{dtype:?}: concrete softplus must be one kernel launch"
        );
        assert_eq!(
            gpu.runtime().stream_waits() - waits,
            0,
            "{dtype:?}: concrete softplus must not drain the stream"
        );
        let direct = download_tensor(gpu.runtime(), &direct).unwrap();
        assert_same_bits(&direct, &composite, &format!("concrete {dtype:?}"));

        // Untracked eager surface: exactly what one eager unary op (`exp`) costs. The
        // eager surface adds one launch of its own per op on top of the kernel's (a direct
        // `exp` is one launch, an eager one two), so the single-op cost is measured rather than
        // assumed; the kernel itself is pinned to one launch by the concrete surface above, and
        // neither surface drains the stream.
        let operand = upload_tensor(gpu.runtime(), &host).unwrap();
        let constant = ctx
            .with_eager_session(&mut gpu, |s| s.constant_from(operand))
            .unwrap();
        let (before, waits) = (launches(&gpu), gpu.runtime().stream_waits());
        let _single = ctx
            .with_eager_session(&mut gpu, |s| s.exp(&constant))
            .unwrap();
        let (single_launches, single_waits) = (
            launches(&gpu) - before,
            gpu.runtime().stream_waits() - waits,
        );
        assert_eq!(
            single_waits, 0,
            "{dtype:?}: an eager op must not drain the stream (#2666)"
        );
        let (before, waits) = (launches(&gpu), gpu.runtime().stream_waits());
        let eager = ctx
            .with_eager_session(&mut gpu, |s| s.softplus(&constant))
            .unwrap();
        assert_eq!(
            launches(&gpu) - before,
            single_launches,
            "{dtype:?}: untracked eager softplus must launch like one eager unary op"
        );
        assert_eq!(
            gpu.runtime().stream_waits() - waits,
            single_waits,
            "{dtype:?}: untracked eager softplus must wait like one eager unary op"
        );
        let eager = {
            let engine: &mut dyn ExecutionEngine = &mut gpu;
            let t = eager
                .runtime()
                .with_eager_session(&mut *engine, |s| s.duplicate_value(&eager))
                .unwrap();
            download(engine, &t)
        };
        assert_same_bits(&eager, &composite, &format!("eager {dtype:?}"));
    }
}

/// #2971: CUDA sigmoid, silu, gelu and gelu_tanh take the backend's fused activation as one
/// launch with no stream drain, and reproduce the shared composite bit for bit (a NaN only as a
/// NaN) on the softplus boundary inputs. The fused regions are compiled with `--fmad=false`, so
/// `gelu_tanh`'s `x + cube * 0.044715` is not contracted into an `fma`, which the composite
/// (one rounded launch per operation) never does either.
///
/// The composite reference is spelled out op by op on the same engine
/// ([`composite_activation_reference`]).
#[test]
#[ignore = "requires CUDA 12.8+ GPU"]
fn test_gpu_sigmoid_silu_gelu_gelu_tanh_are_one_fused_launch_matching_the_composite() {
    use tenferro_tensor::{ActivationOp, TensorAnalytic as _};
    assert!(gpu_available(), "CUDA test requires an available device");
    let mut gpu = cuda_engine();
    let launches = |gpu: &CudaEngine| {
        gpu.runtime()
            .stats()
            .expect("runtime stats")
            .retirement
            .launches
    };
    for op in [
        ActivationOp::Sigmoid,
        ActivationOp::Silu,
        ActivationOp::Gelu,
        ActivationOp::GeluTanh,
    ] {
        for dtype in [DType::F64, DType::F32] {
            let what = format!("{op:?} {dtype:?}");
            let host = softplus_boundary_host(dtype);
            let x = upload_tensor(gpu.runtime(), &host).unwrap();

            let composite = composite_activation_reference(&mut gpu, op, &host);

            // The backend hook accepts the op.
            let fused = gpu
                .activation_read(op, TensorRead::from_tensor(&x))
                .unwrap();
            let fused = download_tensor(gpu.runtime(), &fused).unwrap();
            assert_same_bits(&fused, &composite, &format!("hook {what}"));

            // Concrete surface: one kernel launch, no stream drain of its own.
            let (before, waits) = (launches(&gpu), gpu.runtime().stream_waits());
            let direct = {
                let s: &mut dyn tenferro_tensor::Engine = &mut gpu;
                match op {
                    ActivationOp::Sigmoid => x.sigmoid(s),
                    ActivationOp::Silu => x.silu(s),
                    ActivationOp::Gelu => x.gelu(s),
                    ActivationOp::GeluTanh => x.gelu_tanh(s),
                    other => panic!("unexpected {other:?}"),
                }
                .unwrap()
            };
            assert_eq!(
                launches(&gpu) - before,
                1,
                "{what}: concrete activation must be one kernel launch"
            );
            assert_eq!(
                gpu.runtime().stream_waits() - waits,
                0,
                "{what}: concrete activation must not drain the stream"
            );
            let direct = download_tensor(gpu.runtime(), &direct).unwrap();
            assert_same_bits(&direct, &composite, &format!("concrete {what}"));
        }
    }
}
