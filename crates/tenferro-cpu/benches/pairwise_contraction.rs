use std::env;

use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion};
use num_complex::Complex64;
use tenferro_cpu::CpuEngine;
use tenferro_tensor::{DotGeneralConfig, Tensor, TensorRead};

/// Run `f` on `engine` (keeps the measured call shape of the former session entry).
fn run<R>(
    engine: &mut CpuEngine,
    f: impl FnOnce(&mut dyn tenferro_tensor::Engine) -> R,
) -> tenferro_tensor::Result<R> {
    Ok(f(engine))
}

/// An engine with `threads` workers (serial for one).
fn engine(threads: usize) -> CpuEngine {
    if threads <= 1 {
        CpuEngine::serial()
    } else {
        CpuEngine::new(
            tenferro_cpu::Pool::builder()
                .threads(threads)
                .build()
                .expect("benchmark pool"),
        )
    }
}

const PHYS_DIM: usize = 2;
const CHIS: &[usize] = &[1, 2, 4, 8, 16, 32];

#[derive(Clone, Copy)]
enum PairwiseCase {
    FirstSite,
    EnvBra,
    TmpKet,
    SiteUpdate,
}

impl PairwiseCase {
    fn name(self) -> &'static str {
        match self {
            Self::FirstSite => "first_site",
            Self::EnvBra => "env_bra",
            Self::TmpKet => "tmp_ket",
            Self::SiteUpdate => "site_update",
        }
    }
}

struct Fixtures {
    bra_first: Tensor,
    ket_first: Tensor,
    env: Tensor,
    bra_bulk: Tensor,
    tmp: Tensor,
    ket_bulk: Tensor,
}

struct Configs {
    first_site: DotGeneralConfig,
    env_bra: DotGeneralConfig,
    tmp_ket: DotGeneralConfig,
}

impl Configs {
    fn new() -> Self {
        Self {
            first_site: DotGeneralConfig {
                lhs_contracting_dims: [0].as_slice().into(),
                rhs_contracting_dims: [0].as_slice().into(),
                lhs_batch_dims: [].as_slice().into(),
                rhs_batch_dims: [].as_slice().into(),
            },
            env_bra: DotGeneralConfig {
                lhs_contracting_dims: [0].as_slice().into(),
                rhs_contracting_dims: [0].as_slice().into(),
                lhs_batch_dims: [].as_slice().into(),
                rhs_batch_dims: [].as_slice().into(),
            },
            tmp_ket: DotGeneralConfig {
                lhs_contracting_dims: [0, 1].as_slice().into(),
                rhs_contracting_dims: [0, 1].as_slice().into(),
                lhs_batch_dims: [].as_slice().into(),
                rhs_batch_dims: [].as_slice().into(),
            },
        }
    }
}

fn complex_tensor(shape: &[usize], seed: usize) -> Tensor {
    let len = shape.iter().product();
    let data = (0..len)
        .map(|idx| {
            let real = ((idx * 17 + seed * 13 + 3) % 97) as f64 / 97.0 - 0.5;
            let imag = ((idx * 29 + seed * 7 + 5) % 89) as f64 / 89.0 - 0.5;
            Complex64::new(real, imag)
        })
        .collect();
    Tensor::from_vec_col_major(shape.to_vec(), data).unwrap()
}

fn build_fixtures(phys_dim: usize, chi: usize) -> Fixtures {
    Fixtures {
        bra_first: complex_tensor(&[phys_dim, chi], 1),
        ket_first: complex_tensor(&[phys_dim, chi], 2),
        env: complex_tensor(&[chi, chi], 3),
        bra_bulk: complex_tensor(&[chi, phys_dim, chi], 4),
        tmp: complex_tensor(&[chi, phys_dim, chi], 5),
        ket_bulk: complex_tensor(&[chi, phys_dim, chi], 6),
    }
}

fn benchmark_threads() -> usize {
    env::var("TENFERRO_PAIRWISE_THREADS")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|&threads| threads > 0)
        .unwrap_or(1)
}

fn run_case_normal(
    backend: &mut CpuEngine,
    fixtures: &Fixtures,
    configs: &Configs,
    case: PairwiseCase,
) -> Tensor {
    match case {
        PairwiseCase::FirstSite => run(backend, |__s| {
            __s.dot_general_with_conj_read(
                TensorRead::from_tensor(&fixtures.bra_first),
                TensorRead::from_tensor(&fixtures.ket_first),
                &configs.first_site,
                true,
                false,
            )
        })
        .unwrap()
        .expect("first-site contraction should succeed"),
        PairwiseCase::EnvBra => run(backend, |__s| {
            __s.dot_general_with_conj_read(
                TensorRead::from_tensor(&fixtures.env),
                TensorRead::from_tensor(&fixtures.bra_bulk),
                &configs.env_bra,
                false,
                true,
            )
        })
        .unwrap()
        .expect("environment-bra contraction should succeed"),
        PairwiseCase::TmpKet => run(backend, |__s| {
            __s.dot_general_with_conj_read(
                TensorRead::from_tensor(&fixtures.tmp),
                TensorRead::from_tensor(&fixtures.ket_bulk),
                &configs.tmp_ket,
                false,
                false,
            )
        })
        .unwrap()
        .expect("temporary-ket contraction should succeed"),
        PairwiseCase::SiteUpdate => {
            let tmp = run(backend, |__s| {
                __s.dot_general_with_conj_read(
                    TensorRead::from_tensor(&fixtures.env),
                    TensorRead::from_tensor(&fixtures.bra_bulk),
                    &configs.env_bra,
                    false,
                    true,
                )
            })
            .unwrap()
            .expect("environment-bra contraction should succeed");
            run(backend, |__s| {
                __s.dot_general_with_conj_read(
                    TensorRead::from_tensor(&tmp),
                    TensorRead::from_tensor(&fixtures.ket_bulk),
                    &configs.tmp_ket,
                    false,
                    false,
                )
            })
            .unwrap()
            .expect("temporary-ket contraction should succeed")
        }
    }
}

fn run_case_cached(
    backend: &mut CpuEngine,
    _cache: &mut tenferro_cpu::CpuPlanCache,
    fixtures: &Fixtures,
    configs: &Configs,
    case: PairwiseCase,
) -> Tensor {
    match case {
        PairwiseCase::FirstSite => run(backend, |__s| {
            __s.dot_general_with_conj_read_cached(
                Some(0),
                TensorRead::from_tensor(&fixtures.bra_first),
                TensorRead::from_tensor(&fixtures.ket_first),
                &configs.first_site,
                true,
                false,
            )
        })
        .unwrap()
        .expect("first-site contraction should succeed"),
        PairwiseCase::EnvBra => run(backend, |__s| {
            __s.dot_general_with_conj_read_cached(
                Some(0),
                TensorRead::from_tensor(&fixtures.env),
                TensorRead::from_tensor(&fixtures.bra_bulk),
                &configs.env_bra,
                false,
                true,
            )
        })
        .unwrap()
        .expect("environment-bra contraction should succeed"),
        PairwiseCase::TmpKet => run(backend, |__s| {
            __s.dot_general_with_conj_read_cached(
                Some(0),
                TensorRead::from_tensor(&fixtures.tmp),
                TensorRead::from_tensor(&fixtures.ket_bulk),
                &configs.tmp_ket,
                false,
                false,
            )
        })
        .unwrap()
        .expect("temporary-ket contraction should succeed"),
        PairwiseCase::SiteUpdate => {
            let tmp = run(backend, |__s| {
                __s.dot_general_with_conj_read_cached(
                    Some(0),
                    TensorRead::from_tensor(&fixtures.env),
                    TensorRead::from_tensor(&fixtures.bra_bulk),
                    &configs.env_bra,
                    false,
                    true,
                )
            })
            .unwrap()
            .expect("environment-bra contraction should succeed");
            run(backend, |__s| {
                __s.dot_general_with_conj_read_cached(
                    Some(1),
                    TensorRead::from_tensor(&tmp),
                    TensorRead::from_tensor(&fixtures.ket_bulk),
                    &configs.tmp_ket,
                    false,
                    false,
                )
            })
            .unwrap()
            .expect("temporary-ket contraction should succeed")
        }
    }
}

fn bench_pairwise_contraction(c: &mut Criterion) {
    let cases = [
        PairwiseCase::FirstSite,
        PairwiseCase::EnvBra,
        PairwiseCase::TmpKet,
        PairwiseCase::SiteUpdate,
    ];
    let configs = Configs::new();
    let threads = benchmark_threads();
    let group_name = if threads == 1 {
        "pairwise_contraction/c64/one_thread".to_string()
    } else {
        format!("pairwise_contraction/c64/threads_{threads}")
    };
    let mut group = c.benchmark_group(group_name);

    for &chi in CHIS {
        let fixtures = build_fixtures(PHYS_DIM, chi);
        let params = format!("chi_{chi}_d_{PHYS_DIM}");

        for &case in &cases {
            let case_params = format!("{}/{}", case.name(), params);

            group.bench_function(BenchmarkId::new("normal_per_call", &case_params), |b| {
                let mut backend = engine(threads);
                b.iter(|| {
                    let output = run_case_normal(
                        black_box(&mut backend),
                        black_box(&fixtures),
                        black_box(&configs),
                        black_box(case),
                    );
                    black_box(output.shape().to_vec());
                });
            });

            group.bench_function(
                BenchmarkId::new("cached_analysis_per_call", &case_params),
                |b| {
                    let mut backend = engine(threads);
                    let mut cache = tenferro_cpu::CpuPlanCache::default();
                    b.iter(|| {
                        let output = run_case_cached(
                            black_box(&mut backend),
                            black_box(&mut cache),
                            black_box(&fixtures),
                            black_box(&configs),
                            black_box(case),
                        );
                        black_box(output.shape().to_vec());
                    });
                },
            );
        }
    }

    group.finish();
}

criterion_group!(benches, bench_pairwise_contraction);
criterion_main!(benches);
