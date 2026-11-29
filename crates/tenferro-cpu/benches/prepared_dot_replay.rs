//! #2705: prepared fixed-layout C64 dot replay vs the ordinary cached dot path.
//!
//! Two products `GX -> (GX)G` per pair, serial engine, initialized outputs.
//! Preparation time is reported separately from the warmed two-product time.
//! Arm order alternates per sample. Run pinned to a P-core:
//! `taskset -c 2 cargo bench -p tenferro-cpu --bench prepared_dot_replay`.

use num_complex::Complex64;
use std::hint::black_box;
use std::time::Instant;
use tenferro_cpu::{CpuEngine, DotLayout, PreparedDot};
use tenferro_tensor::{
    DType, DotGeneralAccumulation, DotGeneralConfig, SessionCachedDot, Tensor, TensorRead,
    TensorWrite,
};

const SIDES: [usize; 4] = [5, 33, 49, 53];
const SAMPLES: usize = 7;
const PAIRS: usize = 1000;

fn mat(n: usize, salt: f64) -> Vec<Complex64> {
    (0..n * n)
        .map(|i| {
            Complex64::new(
                ((i * 7 + 3) % 11) as f64 * 0.25 + salt,
                ((i * 5 + 1) % 13) as f64 * 0.125,
            )
        })
        .collect()
}

fn config() -> DotGeneralConfig {
    DotGeneralConfig {
        lhs_contracting_dims: [1usize].as_slice().into(),
        rhs_contracting_dims: [0usize].as_slice().into(),
        lhs_batch_dims: Default::default(),
        rhs_batch_dims: Default::default(),
    }
}

fn tensor(n: usize, v: Vec<Complex64>) -> Tensor {
    Tensor::from_vec_col_major(vec![n, n], v).unwrap()
}

fn cpu_now() -> String {
    let stat = std::fs::read_to_string("/proc/self/stat").unwrap_or_default();
    stat.rsplit(')')
        .next()
        .unwrap_or("")
        .split_whitespace()
        .nth(36)
        .unwrap_or("?")
        .to_string()
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn main() {
    let allowed = std::fs::read_to_string("/proc/self/status")
        .unwrap_or_default()
        .lines()
        .find(|l| l.starts_with("Cpus_allowed_list"))
        .unwrap_or("")
        .to_string();
    println!("{allowed} cpu_at_start={}", cpu_now());
    println!("side,prepare_us,ordinary_pair_us,prepared_pair_us,ratio,bitwise_equal");
    let mut cpus = vec![];
    for n in SIDES {
        let mut engine = CpuEngine::serial();
        let (g, x) = (mat(n, 0.1), mat(n, -0.2));
        let (gt, xt) = (tensor(n, g.clone()), tensor(n, x.clone()));
        let zero = || vec![Complex64::default(); n * n];
        let (mut gx_t, mut gxg_t) = (tensor(n, zero()), tensor(n, zero()));
        let acc = DotGeneralAccumulation::overwrite(DType::C64).unwrap();
        let cfg = config();
        let ordinary = |engine: &mut CpuEngine, gx: &mut Tensor, gxg: &mut Tensor| {
            engine
                .dot_general_read_into_accum_cached(
                    Some(0),
                    TensorRead::from_tensor(&gt),
                    TensorRead::from_tensor(&xt),
                    &cfg,
                    acc,
                    TensorWrite::Tensor(gx),
                )
                .unwrap();
            engine
                .dot_general_read_into_accum_cached(
                    Some(0),
                    TensorRead::from_tensor(gx),
                    TensorRead::from_tensor(&gt),
                    &cfg,
                    acc,
                    TensorWrite::Tensor(gxg),
                )
                .unwrap();
        };
        // Preparation, timed on its own.
        let layout = DotLayout::col_major(&[n, n]);
        let t = Instant::now();
        let plan: PreparedDot<Complex64> = engine
            .with_exec(|e| {
                PreparedDot::new(e, layout.clone(), layout.clone(), layout.clone(), &cfg)
            })
            .unwrap()
            .unwrap();
        let prepare_us = t.elapsed().as_nanos() as f64 / 1e3;
        let (mut gx, mut gxg) = (zero(), zero());
        let (one, z) = (Complex64::new(1.0, 0.0), Complex64::default());
        let prepared = |engine: &mut CpuEngine, gx: &mut [Complex64], gxg: &mut [Complex64]| {
            engine
                .with_exec(|e| {
                    plan.execute_in(e, one, &g, &x, z, gx)?;
                    plan.execute_in(e, one, gx, &g, z, gxg)
                })
                .unwrap()
                .unwrap();
        };
        ordinary(&mut engine, &mut gx_t, &mut gxg_t);
        prepared(&mut engine, &mut gx, &mut gxg);
        let equal = gx == gx_t.as_slice::<Complex64>().unwrap()
            && gxg == gxg_t.as_slice::<Complex64>().unwrap();
        let (mut a_s, mut p_s) = (vec![], vec![]);
        macro_rules! time_pairs {
            ($body:expr) => {{
                let t = Instant::now();
                for _ in 0..PAIRS {
                    $body;
                }
                t.elapsed().as_nanos() as f64 / PAIRS as f64 / 1e3
            }};
        }
        for s in 0..SAMPLES {
            if s % 2 == 0 {
                a_s.push(time_pairs!(ordinary(&mut engine, &mut gx_t, &mut gxg_t)));
                p_s.push(time_pairs!(prepared(&mut engine, &mut gx, &mut gxg)));
            } else {
                p_s.push(time_pairs!(prepared(&mut engine, &mut gx, &mut gxg)));
                a_s.push(time_pairs!(ordinary(&mut engine, &mut gx_t, &mut gxg_t)));
            }
            black_box((&gxg, &gxg_t));
            cpus.push(cpu_now());
        }
        let (a, p) = (median(a_s), median(p_s));
        println!("{n},{prepare_us:.1},{a:.3},{p:.3},{:.3},{equal}", p / a);
    }
    cpus.sort();
    cpus.dedup();
    println!("# cpus_observed={cpus:?} {allowed}");
}
