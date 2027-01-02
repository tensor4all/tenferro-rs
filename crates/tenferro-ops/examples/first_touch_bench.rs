//! Prototype benchmark for #3527: fresh output first touch and page faults.
//!
//! Usage: first_touch_bench <dot|add> <threads> <fresh|kept> <mib_csv> [reps]

use tenferro_core::{
    engine::Engine,
    layout::Layout,
    op::{apply, run_into, Op},
    storage::HostPool,
    tensor::Tensor,
};
use tenferro_cpu::one_route::{engine as make_one_route_engine, serial};
use tenferro_cpu::Pool;
use tenferro_route_ops::{BinaryOp, DotGeneral, Map};

#[cfg(target_os = "linux")]
fn ru_minflt() -> i64 {
    let stat = std::fs::read_to_string("/proc/self/stat").expect("read /proc/self/stat");
    let (_, after_comm) = stat
        .rsplit_once(')')
        .expect("/proc/self/stat has a comm field");
    // Field 10 of /proc/self/stat is minflt; after the comm field it is the
    // eighth whitespace-separated field (state, ppid, pgrp, session, tty_nr,
    // tpgid, flags, minflt).
    after_comm
        .split_whitespace()
        .nth(7)
        .and_then(|value| value.parse::<i64>().ok())
        .expect("/proc/self/stat has a minflt field")
}

#[cfg(not(target_os = "linux"))]
fn ru_minflt() -> i64 {
    eprintln!("first_touch_bench counts minor faults via /proc/self/stat and runs on Linux only");
    std::process::exit(2);
}

fn engine(threads: usize, fresh: bool) -> Engine {
    let engine = if threads <= 1 {
        serial()
    } else {
        make_one_route_engine(
            Pool::builder()
                .threads(threads)
                .build()
                .expect("benchmark pool"),
        )
    };
    if fresh {
        engine.with_host_pool(HostPool::new(0))
    } else {
        engine
    }
}

fn dot_shape(bytes: usize) -> (usize, usize, usize) {
    let m = 500usize;
    let k = 2000usize;
    let n = bytes.div_ceil(m * std::mem::size_of::<f64>()).max(1);
    (m, k, n)
}

#[cfg(target_os = "linux")]
fn page_size() -> usize {
    // SAFETY: sysconf has no preconditions.
    let size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    if size > 0 {
        size as usize
    } else {
        4096
    }
}

#[cfg(not(target_os = "linux"))]
fn page_size() -> usize {
    4096
}

fn host_tensor(dims: [usize; 2], value: f64) -> Tensor {
    let len = dims[0] * dims[1];
    let layout = Layout::compact(&dims).expect("valid layout");
    Tensor::from_host_buffer(layout, vec![value; len].into())
        .ok()
        .expect("host buffer")
        .into_dyn()
}

fn run_fresh<O: Op>(engine: &mut Engine, op: &O, lhs: &Tensor, rhs: &Tensor) {
    let out = apply(op, engine, [lhs, rhs]).unwrap();
    std::hint::black_box(&out);
}

fn run_kept<O: Op>(engine: &mut Engine, op: &O, lhs: &Tensor, rhs: &Tensor, out: &mut Tensor) {
    run_into(op, engine, [lhs, rhs], std::slice::from_mut(out)).unwrap();
}

fn run_once(
    engine: &mut Engine,
    dot: &DotGeneral,
    add: &Map,
    is_dot: bool,
    kept: &mut Option<Tensor>,
    lhs: &Tensor,
    rhs: &Tensor,
) {
    if is_dot {
        if let Some(out) = kept.as_mut() {
            run_kept(engine, dot, lhs, rhs, out);
        } else {
            run_fresh(engine, dot, lhs, rhs);
        }
    } else if let Some(out) = kept.as_mut() {
        run_kept(engine, add, lhs, rhs, out);
    } else {
        run_fresh(engine, add, lhs, rhs);
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let op_name = args.get(1).map(String::as_str).unwrap_or("dot");
    let is_dot = op_name == "dot";
    let threads: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(1);
    let output_mode = args.get(3).map(String::as_str).unwrap_or("fresh");
    let mibs: Vec<usize> = args
        .get(4)
        .map(|s| s.split(',').filter_map(|v| v.parse().ok()).collect())
        .unwrap_or_else(|| vec![1, 4, 16, 64, 256, 1024]);
    let reps: usize = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(3).max(1);
    let fresh = output_mode != "kept";
    let page = page_size();

    let mode = std::env::var("TENFERRO_FIRST_TOUCH_MODE").unwrap_or_else(|_| "default".into());
    let min_bytes =
        std::env::var("TENFERRO_FIRST_TOUCH_MIN_BYTES").unwrap_or_else(|_| "default".into());
    println!(
        "# op={op_name} threads={threads} output_mode={output_mode} first_touch_mode={mode} min_bytes={min_bytes}"
    );
    println!("op,threads,output_mode,bytes,minflt,minflt_per_page,min_ms,median_ms");

    let dot = DotGeneral::new(&[1], &[0], &[], &[]);
    let add = Map::binary(BinaryOp::Add);

    for mib in mibs {
        let bytes = mib * 1024 * 1024;
        let (m, k, n) = dot_shape(bytes);
        // `dot_shape` rounds `n` up, so report and count the actual output.
        let bytes = m * n * std::mem::size_of::<f64>();
        let (lhs, rhs) = if is_dot {
            (host_tensor([m, k], 1.0), host_tensor([k, n], 1.0))
        } else {
            (host_tensor([m, n], 1.0), host_tensor([m, n], 1.0))
        };
        let mut engine = engine(threads, fresh);
        let mut kept = if fresh {
            None
        } else {
            Some(host_tensor([m, n], 0.0))
        };

        // Warm up plans and input pages outside the measurement.
        run_once(&mut engine, &dot, &add, is_dot, &mut kept, &lhs, &rhs);

        let mut samples: Vec<(i64, f64)> = Vec::with_capacity(reps);
        for _ in 0..reps {
            let f0 = ru_minflt();
            let t0 = std::time::Instant::now();
            run_once(&mut engine, &dot, &add, is_dot, &mut kept, &lhs, &rhs);
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            let f1 = ru_minflt();
            samples.push((f1 - f0, ms));
        }
        samples.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
        let min_ms = samples[0].1;
        let median_ms = samples[samples.len() / 2].1;
        let mut flts: Vec<i64> = samples.iter().map(|s| s.0).collect();
        flts.sort();
        let minflt = flts[flts.len() / 2];
        let pages = bytes.div_ceil(page) as f64;
        println!(
            "{op_name},{threads},{output_mode},{bytes},{minflt},{:.2},{:.2},{:.2}",
            minflt as f64 / pages,
            min_ms,
            median_ms
        );
    }
}
