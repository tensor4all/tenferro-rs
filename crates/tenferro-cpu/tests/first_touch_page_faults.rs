//! Regression test for #3527: a large product with a new output must not fault
//! far more than once per page, and the parallel first touch is restricted to
//! fresh contraction outputs of at least 1 MiB with reduction depth above 64.

// `libc::getrusage` is Unix-only; on other targets this test target is empty.
#![cfg(unix)]

use std::sync::{Mutex, Once};

use tenferro_cpu::{CpuEngine, Pool};
use tenferro_tensor::{DotGeneralConfig, Tensor, TensorDot, TensorElementwise, TensorRead};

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

fn parallel_engine() -> CpuEngine {
    // The touch path requires a parallel exec (budget >= 2); keep at least two
    // threads even on a single-core host so the tests always exercise it.
    let threads = std::thread::available_parallelism().map_or(2, |count| count.get().clamp(2, 8));
    let mut engine = CpuEngine::new(Pool::builder().threads(threads).build().expect("test pool"));
    engine.set_buffer_pool_limit_bytes(0);
    engine
}

fn dot_config() -> DotGeneralConfig {
    DotGeneralConfig {
        lhs_contracting_dims: [1].as_slice().into(),
        rhs_contracting_dims: [0].as_slice().into(),
        lhs_batch_dims: [].as_slice().into(),
        rhs_batch_dims: [].as_slice().into(),
    }
}

#[test]
fn fresh_large_dot_general_output_faults_about_once_per_page() {
    let _guard = prepare();

    // Output 500 x 512 f64 = 2 MiB, reduction depth 2000 > 64.
    let (m, k, n) = (500usize, 2000usize, 512usize);
    let output_bytes = m * n * std::mem::size_of::<f64>();
    assert!(output_bytes >= 1024 * 1024);
    let pages = output_bytes.div_ceil(page_size()) as i64;

    let lhs = Tensor::from_vec_col_major(vec![m, k], vec![1.0_f64; m * k]).unwrap();
    let rhs = Tensor::from_vec_col_major(vec![k, n], vec![1.0_f64; k * n]).unwrap();
    let config = dot_config();
    let mut engine = parallel_engine();

    // Warm the plan cache and input pages outside the counted call.
    let warm = engine
        .dot_general_read(
            TensorRead::from_tensor(&lhs),
            TensorRead::from_tensor(&rhs),
            &config,
        )
        .unwrap();
    drop(warm);

    let touches_before = tenferro_cpu_basic::first_touch_count();
    let before = ru_minflt();
    let out = engine
        .dot_general_read(
            TensorRead::from_tensor(&lhs),
            TensorRead::from_tensor(&rhs),
            &config,
        )
        .unwrap();
    let faults = ru_minflt() - before;
    let touches_after = tenferro_cpu_basic::first_touch_count();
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

    let lhs = Tensor::from_vec_col_major(vec![rows, cols], vec![1.0_f64; rows * cols]).unwrap();
    let rhs = Tensor::from_vec_col_major(vec![rows, cols], vec![2.0_f64; rows * cols]).unwrap();
    let mut engine = parallel_engine();

    let warm = engine
        .add_read(TensorRead::from_tensor(&lhs), TensorRead::from_tensor(&rhs))
        .unwrap();
    drop(warm);

    let touches_before = tenferro_cpu_basic::first_touch_count();
    let out = engine
        .add_read(TensorRead::from_tensor(&lhs), TensorRead::from_tensor(&rhs))
        .unwrap();
    let touches_after = tenferro_cpu_basic::first_touch_count();

    assert_eq!(out.shape(), &[rows, cols]);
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

    let lhs = Tensor::from_vec_col_major(vec![m, k], vec![1.0_f64; m * k]).unwrap();
    let rhs = Tensor::from_vec_col_major(vec![k, n], vec![1.0_f64; k * n]).unwrap();
    let config = dot_config();
    let mut engine = parallel_engine();

    let warm = engine
        .dot_general_read(
            TensorRead::from_tensor(&lhs),
            TensorRead::from_tensor(&rhs),
            &config,
        )
        .unwrap();
    drop(warm);

    let touches_before = tenferro_cpu_basic::first_touch_count();
    let out = engine
        .dot_general_read(
            TensorRead::from_tensor(&lhs),
            TensorRead::from_tensor(&rhs),
            &config,
        )
        .unwrap();
    let touches_after = tenferro_cpu_basic::first_touch_count();

    assert_eq!(out.shape(), &[m, n]);
    assert_eq!(
        touches_after, touches_before,
        "a contraction with depth 64 must not run the first-touch pass"
    );
}
