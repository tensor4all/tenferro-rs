#![cfg(feature = "cuda")]

//! The per-variant backward fragments run on a CUDA engine and agree with the CPU
//! (tenferro-rs#2819, closing the device half of #2797's criteria).
//!
//! `f(x, w) = sum(sin(matmul(tanh(t*x + b), w)))` on two `[512, 512]` f64 operands: an
//! elementwise chain the fragments fuse, a `dot_general` fragment, and a `reduce_sum`. Finite by
//! construction (`|tanh|, |sin| <= 1`, `w` scaled by `1/512`); the test asserts the loss and both
//! gradients are finite on both engines (the #2817 discipline).
//!
//! Tolerance: GPU and CPU differ in the transcendental implementations (CUDA `tanh`/`sin`
//! versus libm, a few ULP each) and in the `K = 512` contraction order (`<= K * eps` relative to
//! the operand norm). The bound is `1e-12` of the CPU gradient's max-abs, about 1 order above
//! that analytic estimate (observed: <= 7e-16), and the observed error is printed.
//!
//! Run with: `cargo test -p tenferro-ad --features cuda --test integration
//! gpu_variant_fragments -- --ignored --nocapture`

use std::time::Instant;

use tenferro_ad::{EagerRuntime, EagerTensor};
use tenferro_cpu::CpuEngine;
use tenferro_gpu::cuda::{gpu_available, upload_tensor, CudaDeviceId, CudaEngine};
use tenferro_runtime::{ExecutionEngine, Tensor, TensorRead, TypedTensor};
use tenferro_tensor::Engine;

const N: usize = 512;
const REPS: usize = 20;

fn matrix(seed: u64, scale: f64) -> Tensor {
    let mut state = seed;
    let data = (0..N * N)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0) * scale
        })
        .collect();
    Tensor::from_typed::<f64>(TypedTensor::from_vec_col_major(vec![N, N], data).unwrap())
}

struct Run {
    loss: f64,
    gx: Vec<f64>,
    gw: Vec<f64>,
    warm_us: Vec<f64>,
    hits: u64,
    misses: u64,
    entries: usize,
    /// Variant-table consults of the last warm backward (`hits + misses` delta).
    lookups_last: u64,
}

fn host_vec(t: &Tensor) -> Vec<f64> {
    t.as_slice::<f64>().expect("f64 payload").to_vec()
}

/// Build, backpropagate `REPS + 1` times and read the results back. `prep` places a host
/// operand on the engine; `finish` waits for the engine and returns a host tensor.
fn run<E: ExecutionEngine>(
    engine: &mut E,
    prep: &dyn Fn(&mut E, Tensor) -> Tensor,
    finish: &dyn Fn(&mut E, &Tensor) -> Tensor,
    sync: &dyn Fn(&mut E),
) -> Run {
    let ctx = EagerRuntime::new().unwrap();
    let (t, b) = (0.9_f64, -0.2_f64);
    let tc = prep(
        engine,
        Tensor::from_typed::<f64>(
            TypedTensor::from_vec_col_major(vec![N, N], vec![t; N * N]).unwrap(),
        ),
    );
    let bc = prep(
        engine,
        Tensor::from_typed::<f64>(
            TypedTensor::from_vec_col_major(vec![N, N], vec![b; N * N]).unwrap(),
        ),
    );
    let t_c = ctx
        .with_eager_session(&mut *engine, |s| s.constant_from(tc))
        .unwrap();
    let b_c = ctx
        .with_eager_session(&mut *engine, |s| s.constant_from(bc))
        .unwrap();

    let mut warm_us = Vec::new();
    let mut last: Option<(f64, Vec<f64>, Vec<f64>)> = None;
    let mut lookups_last = 0;
    for rep in 0..=REPS {
        let xd = prep(engine, matrix(1, 1.0));
        let wd = prep(engine, matrix(2, 1.0 / N as f64));
        let x: EagerTensor = ctx
            .with_eager_session(&mut *engine, |s| s.variable_from(xd))
            .unwrap();
        let w: EagerTensor = ctx
            .with_eager_session(&mut *engine, |s| s.variable_from(wd))
            .unwrap();
        let loss = ctx
            .with_eager_session(&mut *engine, |s| {
                let scaled = s.mul(&x, &t_c)?;
                let shifted = s.add(&scaled, &b_c)?;
                let y = s.tanh(&shifted)?;
                let z = s.matmul(&y, &w)?;
                let q = s.sin(&z)?;
                s.reduce_sum(&q, None)
            })
            .unwrap();
        sync(engine);
        let before = ctx.cache_stats().unwrap().variant_fragments;
        let start = Instant::now();
        ctx.with_eager_session(&mut *engine, |s| s.backward(&loss))
            .unwrap();
        sync(engine);
        let elapsed = start.elapsed().as_secs_f64() * 1e6;
        let after = ctx.cache_stats().unwrap().variant_fragments;
        lookups_last = (after.hits + after.misses) - (before.hits + before.misses);
        if rep > 0 {
            warm_us.push(elapsed);
        }
        if rep == REPS {
            let loss_value = ctx
                .with_eager_session(&mut *engine, |s| s.duplicate_value(&loss))
                .unwrap();
            let loss_host = finish(engine, &loss_value);
            let gx = x.grad().unwrap().unwrap().to_tensor(engine).unwrap();
            let gw = w.grad().unwrap().unwrap().to_tensor(engine).unwrap();
            last = Some((
                host_vec(&loss_host)[0],
                host_vec(&finish(engine, &gx)),
                host_vec(&finish(engine, &gw)),
            ));
        }
    }
    let stats = ctx.cache_stats().unwrap().variant_fragments;
    let (loss, gx, gw) = last.unwrap();
    Run {
        loss,
        gx,
        gw,
        warm_us,
        hits: stats.hits,
        misses: stats.misses,
        entries: stats.entries,
        lookups_last,
    }
}

fn median(v: &[f64]) -> f64 {
    let mut v = v.to_vec();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn max_err(a: &[f64], reference: &[f64]) -> (f64, f64) {
    let scale = reference.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    let err = a
        .iter()
        .zip(reference)
        .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()));
    (err, scale)
}

#[test]
#[ignore = "requires a CUDA device"]
fn backward_fragments_run_on_cuda_and_match_the_cpu() {
    assert!(gpu_available(), "CUDA test requires an available device");

    let mut cpu = CpuEngine::serial();
    let cpu_run = run(
        &mut cpu,
        &|_, t| t,
        &|_, t| {
            let v = host_vec(t);
            Tensor::from_typed::<f64>(
                TypedTensor::from_vec_col_major(t.shape().to_vec(), v).unwrap(),
            )
        },
        &|_| {},
    );

    let mut gpu = CudaEngine::open(CudaDeviceId::from_ordinal(0)).expect("open CUDA engine");
    let gpu_run = run(
        &mut gpu,
        &|e, t| upload_tensor(e.runtime(), &t).expect("upload"),
        &|e, t| {
            e.runtime().synchronize().expect("synchronize");
            let session: &mut dyn Engine = e;
            session
                .download_to_host(TensorRead::from_tensor(t))
                .expect("download")
        },
        &|e| e.runtime().synchronize().expect("synchronize"),
    );

    for (name, r) in [("cpu", &cpu_run), ("cuda", &gpu_run)] {
        assert!(r.loss.is_finite(), "{name} loss is not finite");
        assert!(
            r.gx.iter().chain(&r.gw).all(|g| g.is_finite()),
            "{name} gradient is not finite"
        );
        assert!(
            r.gx.iter().any(|g| *g != 0.0) && r.gw.iter().any(|g| *g != 0.0),
            "{name}: all-zero gradient"
        );
    }
    let (ex, sx) = max_err(&gpu_run.gx, &cpu_run.gx);
    let (ew, sw) = max_err(&gpu_run.gw, &cpu_run.gw);
    let el = (gpu_run.loss - cpu_run.loss).abs() / cpu_run.loss.abs().max(1.0);
    eprintln!(
        "#2819 loss cpu={} cuda={} rel={el:e}",
        cpu_run.loss, gpu_run.loss
    );
    eprintln!(
        "#2819 grad x: max|err|={ex:e} max|cpu|={sx:e} ratio={:e}",
        ex / sx
    );
    eprintln!(
        "#2819 grad w: max|err|={ew:e} max|cpu|={sw:e} ratio={:e}",
        ew / sw
    );
    for (name, r) in [("cpu", &cpu_run), ("cuda", &gpu_run)] {
        eprintln!(
            "#2819 {name}: warm backward median={:.1}us min={:.1}us; fragments entries={} hits={} misses={} lookups/last-backward={}",
            median(&r.warm_us),
            r.warm_us.iter().cloned().fold(f64::INFINITY, f64::min),
            r.entries, r.hits, r.misses, r.lookups_last
        );
    }
    assert!(
        ex <= 1e-12 * sx,
        "x gradient differs from the CPU beyond the bound"
    );
    assert!(
        ew <= 1e-12 * sw,
        "w gradient differs from the CPU beyond the bound"
    );
    assert!(el <= 1e-12, "loss differs from the CPU beyond the bound");
    // The fragments are what ran, and they behave as on the CPU: the same table, the same
    // derivations, one consult per node of a warm backward, nothing derived after warm-up.
    assert!(
        gpu_run.lookups_last > 0,
        "fragments were not consulted: the path fell back"
    );
    assert_eq!(gpu_run.entries, cpu_run.entries);
    assert_eq!(gpu_run.misses, cpu_run.misses);
    assert_eq!(gpu_run.hits, cpu_run.hits);
    assert_eq!(gpu_run.lookups_last, cpu_run.lookups_last);
}
