//! The slower T14 rows on the ops of the new route: same warm-ups and sample count as
//! benchmark_cpu_public_api (full profile), but the harness synthesizes its own inputs, so they
//! are not identical to T14's. Outputs are dropped after the timer has stopped.
use std::time::Instant;
use tenferro_core::{
    engine::Engine,
    op::{apply_outputs, Op},
    tensor::Tensor,
};
use tenferro_one_route_linalg::{Cholesky, Det, Lu, Norm, Slogdet, TriangularSolve, Uplo};
fn value(i: usize, seed: u64) -> f64 {
    let x = (i as u64)
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(seed.wrapping_mul(1_442_695_040_888_963_407));
    ((x % 2048) as f64 - 1024.0) / 1024.0
}
fn data(n: usize, seed: u64) -> Vec<f64> {
    (0..n).map(|i| value(i, seed)).collect()
}
fn time(name: &str, e: &mut Engine, op: &impl Op, x: &[&Tensor]) {
    let mut t = vec![];
    for i in 0..18 {
        let t0 = Instant::now();
        let y = match x {
            [a] => apply_outputs(op, e, [*a]),
            [a, b] => apply_outputs(op, e, [*a, *b]),
            _ => unreachable!(),
        }
        .unwrap();
        let dt = t0.elapsed().as_secs_f64() * 1e3;
        drop(std::hint::black_box(y));
        if i >= 3 {
            t.push(dt)
        }
    }
    t.sort_by(f64::total_cmp);
    println!("{name},{:.6}", t[7]);
}
fn main() {
    let threads: usize = std::env::args().nth(1).unwrap().parse().unwrap();
    let mut e = tenferro_cpu::one_route::engine(
        threadteam::Pool::builder()
            .threads(threads)
            .build()
            .unwrap(),
    );
    let n = 1024;
    let mut a = data(n * n, 1);
    for j in 0..n {
        a[j + j * n] += 2.0 + j as f64 / n as f64
    }
    let a = Tensor::new([n, n], &a[..]).unwrap();
    time("lu 1024x1024", &mut e, &Lu, &[&a]);
    time("det 1024x1024", &mut e, &Det, &[&a]);
    time("slogdet 1024x1024", &mut e, &Slogdet, &[&a]);
    let f = Tensor::new([2048, 2048], &data(2048 * 2048, 1)[..]).unwrap();
    time("norm_fro 2048x2048", &mut e, &Norm::default(), &[&f]);
    for n in [2usize, 4, 8, 16] {
        let mut l = vec![0.0; n * n * 1024];
        for b in 0..1024 {
            for c in 0..n {
                for r in c..n {
                    let i = b * n * n + r + c * n;
                    l[i] = if r == c {
                        2.0 + r as f64 / n as f64
                    } else {
                        0.05 * value(i, 1)
                    };
                }
            }
        }
        let l = Tensor::new([n, n, 1024], &l[..]).unwrap();
        let b = Tensor::new([n, 1, 1024], &data(n * 1024, 2)[..]).unwrap();
        let op = TriangularSolve {
            uplo: Uplo::Lower,
            ..Default::default()
        };
        time(
            &format!("batched_triangular_solve 1024x{n}x{n},rhs=1"),
            &mut e,
            &op,
            &[&l, &b],
        );
    }
    let n = 1536;
    let mut s = vec![0.0; n * n];
    for c in 0..n {
        for r in 0..n {
            s[r + c * n] = if r == c {
                4.0 * n as f64
            } else {
                value(r.min(c) * n + r.max(c), 1)
            }
        }
    }
    let s = Tensor::new([n, n], &s[..]).unwrap();
    time("cholesky 1536x1536", &mut e, &Cholesky::default(), &[&s]);
}
