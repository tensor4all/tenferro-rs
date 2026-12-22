//! Same-library CUDA driver comparison on resident packed batches.
//! Run with --help for the grid. Accuracy includes both vector modes,
//! timing includes only the selected operation and a stream synchronization.

#[path = "../tests/integration/gpu_linalg/svd_batched.rs"]
mod svd_batched;

use std::{env, hint::black_box, time::Instant};
use svd_batched::{Batch, Case, STRESS};
use tenferro_gpu::cuda::{CudaDeviceId, CudaEngine};
use tenferro_linalg::{provider::LinalgBackend, SvdDriver, SvdOptions};
use tenferro_tensor::{DType, Tensor};

struct Args {
    dtypes: Vec<DType>,
    ns: Vec<usize>,
    bs: Vec<usize>,
    drivers: Vec<SvdDriver>,
    warmup: usize,
    iters: usize,
    values_only: bool,
    include_stress: bool,
}

fn sizes(list: &str) -> Vec<usize> {
    list.split(',')
        .map(|s| {
            let size = s.parse().expect("expected an integer matrix or batch size");
            assert!(size > 0, "timing requires positive matrix and batch sizes");
            size
        })
        .collect()
}

impl Args {
    fn parse() -> Self {
        let mut args = Self {
            dtypes: vec![DType::F64, DType::F32, DType::C64, DType::C32],
            ns: vec![8, 16, 32],
            bs: vec![16, 64, 256],
            drivers: vec![
                SvdDriver::Auto,
                SvdDriver::Fast,
                SvdDriver::Jacobi,
                SvdDriver::QrBased,
            ],
            warmup: 5,
            iters: 25,
            values_only: false,
            include_stress: false,
        };
        let mut cli = env::args().skip(1);
        while let Some(flag) = cli.next() {
            let mut value = || {
                cli.next()
                    .unwrap_or_else(|| panic!("missing value for {flag}"))
            };
            match flag.as_str() {
                "--bench" => {} // appended by cargo bench
                "--help" | "-h" => {
                    println!(
                        "cuda_svd_batched [defaults below]
  --dtypes f64,f32,c64,c32  --ns 8,16,32  --bs 16,64,256
  --drivers auto,fast,jacobi,qr  --warmup 5  --iters 25
  --values-only      time svd_values instead of thin svd
  --include-stress   add rank-deficient, repeated and geometric spectra to accuracy (n >= 2)
  --help             show these options"
                    );
                    std::process::exit(0);
                }
                "--ns" => args.ns = sizes(&value()),
                "--bs" => args.bs = sizes(&value()),
                "--dtypes" => {
                    args.dtypes = value()
                        .split(',')
                        .map(|s| match s {
                            "f64" => DType::F64,
                            "f32" => DType::F32,
                            "c64" => DType::C64,
                            "c32" => DType::C32,
                            _ => panic!("unknown SVD dtype {s}"),
                        })
                        .collect()
                }
                "--drivers" => {
                    args.drivers = value()
                        .split(',')
                        .map(|s| match s {
                            "auto" => SvdDriver::Auto,
                            "fast" => SvdDriver::Fast,
                            "jacobi" => SvdDriver::Jacobi,
                            "qr" => SvdDriver::QrBased,
                            _ => panic!("unknown SVD driver {s}"),
                        })
                        .collect()
                }
                "--warmup" => args.warmup = value().parse().expect("invalid warmup count"),
                "--iters" => args.iters = value().parse().expect("invalid timing count"),
                "--values-only" => args.values_only = true,
                "--include-stress" => args.include_stress = true,
                _ => panic!("unknown flag {flag}, see --help"),
            }
        }
        assert!(args.iters > 0, "--iters must be positive");
        assert!(
            !args.include_stress || !args.ns.contains(&1),
            "--include-stress requires n >= 2"
        );
        args
    }
}

fn time(engine: &mut CudaEngine, device: &Tensor, driver: SvdDriver, args: &Args) {
    let runtime = engine.runtime().clone();
    let options = SvdOptions::default().driver(driver);
    let mut run = || {
        if args.values_only {
            black_box(
                engine
                    .svd_values_with_driver(black_box(device), driver)
                    .unwrap(),
            );
        } else {
            black_box(engine.svd_with_options(black_box(device), options).unwrap());
        }
        runtime.synchronize().unwrap();
    };
    for _ in 0..args.warmup {
        run();
    }
    let mut samples = Vec::with_capacity(args.iters);
    let uploads = runtime.host_uploads();
    for _ in 0..args.iters {
        let start = Instant::now();
        run();
        samples.push(start.elapsed().as_secs_f64() * 1000.0);
    }
    let uploads = runtime.host_uploads() - uploads;
    samples.sort_unstable_by(f64::total_cmp);
    let median = (samples[(args.iters - 1) / 2] + samples[args.iters / 2]) / 2.0;
    let mean = samples.iter().sum::<f64>() / args.iters as f64;
    println!(
        "{:?} {} {} {driver:?} {median:.6} {mean:.6} {uploads}",
        device.dtype(),
        device.shape()[0],
        device.shape()[2]
    );
}

fn main() {
    let args = Args::parse();
    let mut engine = CudaEngine::open(CudaDeviceId::from_ordinal(0)).unwrap();
    let mut inputs = Vec::new();
    println!("# Untimed accuracy, maximum over batch members");
    println!("dtype n b case driver rel_recon orth_u orth_v svd_values_max_diff max_s_err");
    for &dtype in &args.dtypes {
        for &n in &args.ns {
            for &b in &args.bs {
                let cases = std::iter::once(Case::Dense)
                    .chain(STRESS.into_iter().filter(|_| args.include_stress));
                for case in cases {
                    let batch = Batch::new(&engine, dtype, &[n, n, b], case);
                    for &driver in &args.drivers {
                        let ([rel, u, v, delta], error) =
                            batch.measure_accuracy(&mut engine, driver, false);
                        let max_s_err =
                            error.map_or_else(|| "-".to_owned(), |err| format!("{err:.6e}"));
                        println!("{dtype:?} {n} {b} {case:?} {driver:?} {rel:.6e} {u:.6e} {v:.6e} {delta:.6e} {max_s_err}");
                    }
                    if matches!(case, Case::Dense) {
                        inputs.push(batch.device);
                    }
                }
            }
        }
    }
    let op = if args.values_only {
        "svd_values"
    } else {
        "svd"
    };
    println!(
        "# Synchronized dense {op}, ms/call, warmup={} iters={}",
        args.warmup, args.iters
    );
    println!("dtype n b driver median_ms mean_ms host_uploads");
    for device in &inputs {
        for &driver in &args.drivers {
            time(&mut engine, device, driver, &args);
        }
    }
}
