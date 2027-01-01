//! Regression test for #3527: a large product with a new output must not fault
//! far more than once per page.

// `libc::getrusage` is Unix-only; on other targets this test target is empty.
#![cfg(unix)]

use tenferro_core::{layout::Layout, op::apply, storage::HostPool, tensor::Tensor};
use tenferro_cpu::one_route::{engine, CpuEngineExt};
use tenferro_cpu::Pool;
use tenferro_route_ops::DotGeneral;

// This integration test target contains one test, so the process-wide
// RUSAGE_SELF counter has no concurrent test work in this process. The engine
// and its workers are created and warmed before the counted call.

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

#[test]
fn fresh_large_dot_general_output_faults_about_once_per_page() {
    // This test target contains one test, so overriding the prototype knobs is
    // process-safe and makes the counted call independent of the caller's
    // environment: exercise the touch path and keep the size threshold default.
    std::env::set_var("TENFERRO_FIRST_TOUCH_MODE", "touch");
    std::env::remove_var("TENFERRO_FIRST_TOUCH_MIN_BYTES");

    let (m, k, n) = (256usize, 256usize, 8192usize);
    let output_bytes = m * n * std::mem::size_of::<f64>();
    let pages = output_bytes.div_ceil(page_size()) as i64;

    let lhs = large_tensor([m, k], 1.0);
    let rhs = large_tensor([k, n], 1.0);
    let op = DotGeneral::new(&[1], &[0], &[], &[]);
    // The touch path requires a parallel exec (budget >= 2); keep at least two
    // threads even on a single-core host so the test always exercises it.
    let threads = std::thread::available_parallelism().map_or(2, |count| count.get().clamp(2, 8));
    let pool = Pool::builder().threads(threads).build().expect("test pool");
    let mut engine = engine(pool).with_host_pool(HostPool::new(0));
    assert!(
        engine.threads() >= 2,
        "expected a parallel one-route engine"
    );

    // Warm the plan cache and input pages outside the counted call.
    let warm = apply(&op, &mut engine, [&lhs, &rhs]).unwrap();
    drop(warm);

    let before = ru_minflt();
    let out = apply(&op, &mut engine, [&lhs, &rhs]).unwrap();
    let faults = ru_minflt() - before;
    drop(out);

    assert!(
        faults <= pages + pages / 4,
        "fresh {output_bytes}-byte output took {faults} minor faults for {pages} pages ({:.2} per page)",
        faults as f64 / pages as f64
    );
}
