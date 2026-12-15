//! Need-before-implementation workload for tenferro-rs #3111: a Complex64 MPS
//! sweep made of rank 2–4 contractions, SVD and QR, run on the concrete API with
//! a one-thread `CpuEngine`.
//!
//! One sweep over `L` sites, bond dimension `chi`, physical dimension 2:
//!
//! - left to right, per bond: `theta = A_i A_{i+1}` (rank 3 x rank 3 -> rank 4),
//!   reshape to a matrix, thin SVD, truncate `U` to `chi` columns,
//!   `A_{i+1} = U^H theta`, and grow the left environment with the three-operand
//!   `E' = einsum("ab,adc,bde->ce", E, A_i, conj(A_i))`;
//! - right to left, per site: QR of `A_i` reshaped to `[l*d, r]`, then
//!   `A_{i+1} = R A_{i+1}`.
//!
//! The three-operand environment einsum is the only call whose contraction tree
//! needs the greedy planner; every other einsum has two operands.
//!
//! ```text
//! cargo run --release -p tenferro-linalg --example mps_sweep_probe -- <chi> <sweeps>
//! cargo run --release -p tenferro-linalg --example mps_sweep_probe -- <chi> <calls> plan
//! ```
//!
//! The first form prints the wall time per sweep. The `plan` form times only
//! `ContractionTree::optimize` for the environment einsum at that `chi`, the
//! planning a three-operand concrete einsum repeats on every call.

use std::time::Instant;

use num_complex::Complex64;
use tenferro_cpu::CpuEngine;
use tenferro_einsum::{ContractionTree, EinsumOps, Subscripts};
use tenferro_linalg::LinalgOps;
use tenferro_runtime::{CoreOps, Tensor, TypedTensor};
use tenferro_tensor::SliceConfig;

type Outcome<T> = Result<T, Box<dyn std::error::Error>>;

const SITES: usize = 16;
const PHYS: usize = 2;

fn complex_tensor(shape: &[usize], seed: usize) -> Outcome<Tensor> {
    let len = shape.iter().product();
    let data = (0..len)
        .map(|idx| {
            let real = ((idx * 17 + seed * 13 + 3) % 97) as f64 / 97.0 - 0.5;
            let imag = ((idx * 29 + seed * 7 + 5) % 89) as f64 / 89.0 - 0.5;
            Complex64::new(real, imag)
        })
        .collect();
    Ok(Tensor::from_typed::<Complex64>(
        TypedTensor::from_vec_col_major(shape.to_vec(), data)?,
    ))
}

fn initial_mps(chi: usize) -> Outcome<Vec<Tensor>> {
    (0..SITES)
        .map(|site| {
            let left = if site == 0 { 1 } else { chi };
            let right = if site + 1 == SITES { 1 } else { chi };
            complex_tensor(&[left, PHYS, right], site + 1)
        })
        .collect()
}

fn sweep(mps: &mut [Tensor], chi: usize, engine: &mut CpuEngine) -> Outcome<f64> {
    let mut env = complex_tensor(&[1, 1], 0)?;
    for i in 0..SITES - 1 {
        let (l, r) = (mps[i].shape()[0], mps[i + 1].shape()[2]);
        let theta = [&mps[i], &mps[i + 1]].einsum("adb,bec->adec", engine)?;
        let matrix = theta.reshape(&[l * PHYS, PHYS * r], engine)?;
        let svd = matrix.svd(engine)?;
        let keep = svd.u.shape()[1].min(chi);
        let u = svd.u.slice(
            SliceConfig {
                starts: vec![0, 0],
                limits: vec![l * PHYS, keep],
                strides: vec![1, 1],
            },
            engine,
        )?;
        let rest = [&u.conj(engine)?, &matrix].einsum("xk,xy->ky", engine)?;
        mps[i] = u.reshape(&[l, PHYS, keep], engine)?;
        mps[i + 1] = rest.reshape(&[keep, PHYS, r], engine)?;
        let conj = mps[i].conj(engine)?;
        env = [&env, &mps[i], &conj].einsum("ab,adc,bde->ce", engine)?;
    }
    for i in (0..SITES - 1).rev() {
        let (l, r) = (mps[i].shape()[0], mps[i].shape()[2]);
        let qr = mps[i].reshape(&[l * PHYS, r], engine)?.qr(engine)?;
        let k = qr.q.shape()[1];
        mps[i] = qr.q.reshape(&[l, PHYS, k], engine)?;
        mps[i + 1] = [&qr.r, &mps[i + 1]].einsum("ab,bdc->adc", engine)?;
    }
    let norm = env.as_slice::<Complex64>()?.iter().map(|z| z.norm()).sum();
    Ok(norm)
}

/// Plan `"ab,adc,bde->ce"` for an environment of width `chi` `calls` times.
fn plan_only(chi: usize, calls: usize) -> Outcome<()> {
    // a=0 b=1 c=2 d=3 e=4
    let subscripts = Subscripts::new(&[&[0, 1], &[0, 3, 2], &[1, 3, 4]], &[2, 4]);
    let env = [chi, chi];
    let site = [chi, PHYS, chi];
    let shapes = [&env[..], &site[..], &site[..]];
    let reference = ContractionTree::optimize(&subscripts, &shapes)?;
    for _ in 0..calls / 10 {
        std::hint::black_box(ContractionTree::optimize(&subscripts, &shapes)?);
    }
    let start = Instant::now();
    for _ in 0..calls {
        let tree = ContractionTree::optimize(
            std::hint::black_box(&subscripts),
            std::hint::black_box(&shapes),
        )?;
        std::hint::black_box(tree);
    }
    let elapsed = start.elapsed();
    println!(
        "plan chi={chi} calls={calls} per_call_ns={:.1} path={:?}",
        elapsed.as_secs_f64() * 1e9 / calls as f64,
        (0..reference.step_count())
            .map(|step| reference.step_pair(step))
            .collect::<Vec<_>>()
    );
    Ok(())
}

fn main() -> Outcome<()> {
    let mut args = std::env::args().skip(1);
    let chi: usize = args.next().map_or(Ok(32), |s| s.parse())?;
    let sweeps: usize = args.next().map_or(Ok(200), |s| s.parse())?;
    if args.next().as_deref() == Some("plan") {
        return plan_only(chi, sweeps);
    }
    let mut engine = CpuEngine::new(tenferro_cpu::Pool::builder().threads(1).build()?);
    assert_eq!(engine.num_threads(), 1, "the probe must run one thread");

    let mut mps = initial_mps(chi)?;
    // Warm-up: fills the pool and any plan caches.
    for _ in 0..3 {
        sweep(&mut mps, chi, &mut engine)?;
    }
    let start = Instant::now();
    let mut check = 0.0;
    for _ in 0..sweeps {
        check += sweep(&mut mps, chi, &mut engine)?;
    }
    let elapsed = start.elapsed();
    println!(
        "chi={chi} sites={SITES} sweeps={sweeps} per_sweep_us={:.1} check={check:.6e}",
        elapsed.as_secs_f64() * 1e6 / sweeps as f64
    );
    Ok(())
}
