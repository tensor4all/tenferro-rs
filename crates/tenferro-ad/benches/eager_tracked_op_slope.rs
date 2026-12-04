//! The #2775 reproducer as a bench: per-op cost of a chain of `exp` on f32
//! `[2,2]`, tracked (variable input) against untracked (constant input) and
//! against the concrete `exp_read` call.
//!
//! Run pinned: `taskset -c 2 cargo bench -p tenferro-ad --bench eager_tracked_op_slope`.
//! `THREADS` selects a pooled engine instead of the serial one.

use std::hint::black_box;
use std::time::Instant;

use tenferro_ad::{EagerRuntime, EagerTensor, Tensor};
use tenferro_cpu::{CpuEngine, Pool};
use tenferro_tensor::{TensorAnalytic, TensorRead};

fn median_us(reps: usize, mut f: impl FnMut()) -> f64 {
    for _ in 0..reps / 10 {
        f();
    }
    let mut v: Vec<f64> = (0..reps)
        .map(|_| {
            let t = Instant::now();
            f();
            t.elapsed().as_secs_f64() * 1e6
        })
        .collect();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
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

fn main() {
    let threads: usize = std::env::var("THREADS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(1);
    let mut e = if threads > 1 {
        CpuEngine::new(Pool::builder().threads(threads).build().expect("pool"))
    } else {
        CpuEngine::serial()
    };
    let rt = EagerRuntime::new().expect("runtime");
    let x = || Tensor::from_vec_col_major(vec![2, 2], vec![0.1f32, 0.2, 0.3, 0.4]).expect("tensor");
    let (c, v) = (
        rt.constant_from(x()).expect("constant"),
        rt.variable_from(x()).expect("variable"),
    );
    let chain = |e: &mut CpuEngine, input: &EagerTensor, n: usize| {
        rt.with_eager_session(e, |s| {
            let mut cur = s.exp(input)?;
            for _ in 1..n {
                cur = s.exp(&cur)?;
            }
            Ok::<_, tenferro_ad::Error>(cur)
        })
        .expect("chain")
    };
    println!("cpu_at_start={} threads={}", cpu_now(), e.num_threads());
    let mut rows = Vec::new();
    for n in [10usize, 100] {
        let reps = 20_000 / n;
        let x0 = x();
        let concrete = median_us(reps, || {
            let mut cur = e.exp_read(TensorRead::from_tensor(&x0)).expect("exp_read");
            for _ in 1..n {
                cur = e.exp_read(TensorRead::from_tensor(&cur)).expect("exp_read");
            }
            black_box(cur);
        });
        let untracked = median_us(reps, || {
            black_box(chain(&mut e, &c, n));
        });
        let tracked = median_us(reps, || {
            black_box(chain(&mut e, &v, n));
        });
        println!("N={n:3}: concrete {concrete:.2} us | untracked {untracked:.2} us | tracked {tracked:.2} us");
        rows.push([concrete, untracked, tracked]);
    }
    let s = |i: usize| (rows[1][i] - rows[0][i]) / 90.0;
    println!(
        "slope_us_per_op threads={}: concrete {:.2} | untracked {:.2} | tracked {:.2}",
        e.num_threads(),
        s(0),
        s(1),
        s(2)
    );
    println!("cpu_at_end={}", cpu_now());
}
