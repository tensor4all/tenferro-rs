//! Regression test for #3527: a large product with a new output must not fault
//! far more than once per page, and the parallel first touch is restricted to
//! fresh contraction outputs of at least 1 MiB with reduction depth above 64.

// `libc::getrusage` is Unix-only; on other targets this test target is empty.
#![cfg(unix)]

use std::sync::{Mutex, Once};

use tenferro_core::{
    layout::Layout,
    op::apply,
    storage::{first_touch_count, HostPool},
    tensor::Tensor,
};
use tenferro_cpu::one_route::{engine, serial, CpuEngineExt};
use tenferro_cpu::Pool;
use tenferro_route_ops::{BinaryOp, DotGeneral, Map, MatMul};

// The process-wide environment knobs are read once per process, and the
// page-fault test reads the process-wide RUSAGE_SELF counter, so tests in this
// target run one at a time.
static TEST_LOCK: Mutex<()> = Mutex::new(());
static ENV: Once = Once::new();

fn prepare() -> std::sync::MutexGuard<'static, ()> {
    let guard = TEST_LOCK.lock().unwrap();
    ENV.call_once(|| {
        std::env::set_var("TENFERRO_FIRST_TOUCH_MODE", "touch");
        std::env::remove_var("TENFERRO_FIRST_TOUCH_MIN_BYTES");
    });
    guard
}

fn ru_minflt() -> i64 {
    // SAFETY: getrusage writes the struct on success.
    let mut usage = std::mem::MaybeUninit::<libc::rusage>::uninit();
    let rc = unsafe { libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()) };
    assert_eq!(rc, 0, "getrusage(RUSAGE_SELF) failed");
    // SAFETY: getrusage succeeded and initialized `usage`.
    unsafe { usage.assume_init().ru_minflt }
}

fn page_size() -> usize {
    // SAFETY: sysconf has no preconditions.
    let size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    if size > 0 {
        size as usize
    } else {
        4096
    }
}

fn large_tensor(dims: [usize; 2], value: f64) -> Tensor {
    let layout = Layout::compact(&dims).expect("valid layout");
    Tensor::from_host_buffer(layout, vec![value; dims[0] * dims[1]].into())
        .ok()
        .expect("host buffer")
        .into_dyn()
}

fn parallel_engine() -> tenferro_core::engine::Engine {
    // The touch path requires a parallel exec (budget >= 2); keep at least two
    // threads even on a single-core host so the tests always exercise it.
    let threads = std::thread::available_parallelism().map_or(2, |count| count.get().clamp(2, 8));
    let pool = Pool::builder().threads(threads).build().expect("test pool");
    let engine = engine(pool).with_host_pool(HostPool::new(0));
    assert!(
        engine.threads() >= 2,
        "expected a parallel one-route engine"
    );
    engine
}

#[test]
fn fresh_large_dot_general_output_faults_about_once_per_page() {
    let _guard = prepare();

    // Output 500 x 512 f64 = 2 MiB, reduction depth 2000 > 64.
    let (m, k, n) = (500usize, 2000usize, 512usize);
    let output_bytes = m * n * std::mem::size_of::<f64>();
    assert!(output_bytes >= 1024 * 1024);
    let pages = output_bytes.div_ceil(page_size()) as i64;

    let lhs = large_tensor([m, k], 1.0);
    let rhs = large_tensor([k, n], 1.0);
    let op = DotGeneral::new(&[1], &[0], &[], &[]);
    let mut engine = parallel_engine();

    // Warm the plan cache and input pages outside the counted call.
    let warm = apply(&op, &mut engine, [&lhs, &rhs]).unwrap();
    drop(warm);

    let touches_before = first_touch_count();
    let before = ru_minflt();
    let out = apply(&op, &mut engine, [&lhs, &rhs]).unwrap();
    let faults = ru_minflt() - before;
    let touches_after = first_touch_count();
    drop(out);

    assert!(
        touches_after > touches_before,
        "the contraction path did not run the first-touch pass"
    );
    assert!(
        faults <= pages + pages / 4,
        "fresh {output_bytes}-byte output took {faults} minor faults for {pages} pages ({:.2} per page)",
        faults as f64 / pages as f64
    );
}

#[test]
fn elementwise_add_of_the_same_size_does_not_first_touch() {
    let _guard = prepare();

    let (rows, cols) = (500usize, 512usize);
    let output_bytes = rows * cols * std::mem::size_of::<f64>();
    assert!(output_bytes >= 1024 * 1024);

    let lhs = large_tensor([rows, cols], 1.0);
    let rhs = large_tensor([rows, cols], 2.0);
    let op = Map::binary(BinaryOp::Add);
    let mut engine = parallel_engine();

    let warm = apply(&op, &mut engine, [&lhs, &rhs]).unwrap();
    drop(warm);

    let touches_before = first_touch_count();
    let out = apply(&op, &mut engine, [&lhs, &rhs]).unwrap();
    let touches_after = first_touch_count();

    assert_eq!(out.layout().dims(), &[rows, cols]);
    assert_eq!(
        touches_after, touches_before,
        "elementwise add must not run the first-touch pass"
    );
}

#[test]
fn contraction_with_depth_at_most_64_does_not_first_touch() {
    let _guard = prepare();

    // Output 500 x 512 f64 = 2 MiB, reduction depth exactly 64.
    let (m, k, n) = (500usize, 64usize, 512usize);
    let output_bytes = m * n * std::mem::size_of::<f64>();
    assert!(output_bytes >= 1024 * 1024);

    let lhs = large_tensor([m, k], 1.0);
    let rhs = large_tensor([k, n], 1.0);
    let op = DotGeneral::new(&[1], &[0], &[], &[]);
    let mut engine = parallel_engine();

    let warm = apply(&op, &mut engine, [&lhs, &rhs]).unwrap();
    drop(warm);

    let touches_before = first_touch_count();
    let out = apply(&op, &mut engine, [&lhs, &rhs]).unwrap();
    let touches_after = first_touch_count();

    assert_eq!(out.layout().dims(), &[m, n]);
    assert_eq!(
        touches_after, touches_before,
        "a contraction with depth 64 must not run the first-touch pass"
    );
}

#[test]
fn pool_hit_does_not_first_touch() {
    let _guard = prepare();

    // Output 500 x 512 f64 = 2 MiB, reduction depth 2000 > 64.
    let (m, k, n) = (500usize, 2000usize, 512usize);
    let lhs = large_tensor([m, k], 1.0);
    let rhs = large_tensor([k, n], 1.0);
    let op = DotGeneral::new(&[1], &[0], &[], &[]);
    let pool = Pool::builder().threads(2).build().expect("test pool");
    let mut engine = engine(pool).with_host_pool(HostPool::new(4 * 1024 * 1024));

    // The first output is fresh and returns to the pool when dropped; the
    // second allocation reuses that block and must not touch it.
    let warm = apply(&op, &mut engine, [&lhs, &rhs]).unwrap();
    drop(warm);
    assert_eq!(engine.host_pool().stats().idle_blocks, 1);

    let touches_before = first_touch_count();
    let out = apply(&op, &mut engine, [&lhs, &rhs]).unwrap();
    let touches_after = first_touch_count();

    assert_eq!(out.layout().dims(), &[m, n]);
    assert_eq!(
        touches_after, touches_before,
        "a reused pool block must not run the first-touch pass"
    );
}

#[test]
fn contraction_output_below_one_mib_does_not_first_touch() {
    let _guard = prepare();

    // Output 500 x 100 f64 = 400,000 bytes < 1 MiB, reduction depth 2000 > 64.
    let (m, k, n) = (500usize, 2000usize, 100usize);
    let output_bytes = m * n * std::mem::size_of::<f64>();
    assert!(output_bytes < 1024 * 1024);
    let lhs = large_tensor([m, k], 1.0);
    let rhs = large_tensor([k, n], 1.0);
    let op = DotGeneral::new(&[1], &[0], &[], &[]);
    let mut engine = parallel_engine();

    let touches_before = first_touch_count();
    let out = apply(&op, &mut engine, [&lhs, &rhs]).unwrap();
    let touches_after = first_touch_count();

    assert_eq!(out.layout().dims(), &[m, n]);
    assert_eq!(
        touches_after, touches_before,
        "an output below 1 MiB must not run the first-touch pass"
    );
}

#[test]
fn serial_engine_does_not_first_touch() {
    let _guard = prepare();

    // Output 500 x 512 f64 = 2 MiB, reduction depth 2000 > 64.
    let (m, k, n) = (500usize, 2000usize, 512usize);
    let lhs = large_tensor([m, k], 1.0);
    let rhs = large_tensor([k, n], 1.0);
    let op = DotGeneral::new(&[1], &[0], &[], &[]);
    let mut engine = serial().with_host_pool(HostPool::new(0));

    let touches_before = first_touch_count();
    let out = apply(&op, &mut engine, [&lhs, &rhs]).unwrap();
    let touches_after = first_touch_count();

    assert_eq!(out.layout().dims(), &[m, n]);
    assert_eq!(
        touches_after, touches_before,
        "a serial engine must not run the parallel first-touch pass"
    );
}

#[test]
fn mat_mul_uses_the_first_touch_pass() {
    let _guard = prepare();

    // Output 500 x 512 f64 = 2 MiB, reduction depth 2000 > 64.
    let (m, k, n) = (500usize, 2000usize, 512usize);
    let output_bytes = m * n * std::mem::size_of::<f64>();
    assert!(output_bytes >= 1024 * 1024);
    let lhs = large_tensor([m, k], 1.0);
    let rhs = large_tensor([k, n], 1.0);
    let mut engine = parallel_engine();

    let warm = apply(&MatMul, &mut engine, [&lhs, &rhs]).unwrap();
    drop(warm);

    let touches_before = first_touch_count();
    let out = apply(&MatMul, &mut engine, [&lhs, &rhs]).unwrap();
    let touches_after = first_touch_count();

    assert_eq!(out.layout().dims(), &[m, n]);
    assert!(
        touches_after > touches_before,
        "MatMul on a fresh large output did not run the first-touch pass"
    );
}
