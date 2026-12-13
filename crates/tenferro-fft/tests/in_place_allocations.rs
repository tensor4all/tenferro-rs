//! In-place multi-axis FFTs (#2985) stage no whole grid. Counts every Rust
//! allocation, including lane-worker ones, through a counting global allocator
//! (the pattern of `into_allocations.rs`). Run this binary alone: its single
//! test keeps the harness and other cases out of the measurement window.
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use num_complex::Complex64;
use tenferro_cpu::CpuEngine;
use tenferro_fft::{FftExecutor, FftnOptions};
use tenferro_tensor::{Dest, Tensor, TensorWrite, TypedTensorViewMut, TypedTensorWrite};

static ENABLED: AtomicBool = AtomicBool::new(false);
static COUNT: AtomicUsize = AtomicUsize::new(0);
static BYTES: AtomicUsize = AtomicUsize::new(0);
static LARGEST: AtomicUsize = AtomicUsize::new(0);
struct CountingAllocator;
fn record(size: usize) {
    if ENABLED.load(Ordering::Relaxed) {
        COUNT.fetch_add(1, Ordering::Relaxed);
        BYTES.fetch_add(size, Ordering::Relaxed);
        LARGEST.fetch_max(size, Ordering::Relaxed);
    }
}
// SAFETY: every allocator argument is forwarded unchanged to System.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record(layout.size());
        // SAFETY: original allocation layout.
        unsafe { System.alloc(layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record(layout.size());
        // SAFETY: original allocation layout.
        unsafe { System.alloc_zeroed(layout) }
    }
    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        record(size);
        // SAFETY: original allocation and requested size.
        unsafe { System.realloc(pointer, layout, size) }
    }
    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        // SAFETY: this allocation originated from System.
        unsafe { System.dealloc(pointer, layout) }
    }
}
#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

/// Allocation count, total requested bytes and largest single request of `f`.
fn measure(f: impl FnOnce()) -> (usize, usize, usize) {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            ENABLED.store(false, Ordering::SeqCst);
        }
    }
    COUNT.store(0, Ordering::Relaxed);
    BYTES.store(0, Ordering::Relaxed);
    LARGEST.store(0, Ordering::Relaxed);
    ENABLED.store(true, Ordering::SeqCst);
    let reset = Reset;
    f();
    drop(reset);
    (
        COUNT.load(Ordering::Relaxed),
        BYTES.load(Ordering::Relaxed),
        LARGEST.load(Ordering::Relaxed),
    )
}

#[test]
fn multi_axis_in_place_allocates_no_grid_sized_buffer() {
    let pool = tenferro_cpu::Pool::builder().threads(4).build().unwrap();
    // Warm Rayon's first-sleep allocations before reserving workers, as in
    // into_allocations.rs.
    std::thread::sleep(std::time::Duration::from_millis(300));
    let mut engines = [CpuEngine::serial(), CpuEngine::new(pool)];
    eprintln!("effective CPU widths: 1, {}", engines[1].num_threads());
    // 64 * 32 * 32 = 65536 complex values = 1 MiB, above the lane-parallel threshold.
    let shape = [64, 32, 32];
    let count: usize = shape.iter().product();
    let payload = count * std::mem::size_of::<Complex64>();
    let values: Vec<_> = (0..count)
        .map(|i| Complex64::new((i % 17) as f64, (i % 5) as f64))
        .collect();
    // Control: on a fresh engine (empty buffer pool) the out-of-place schedule
    // requests a full-size intermediate for every axis but the last, so this
    // measurement does see grid-sized requests when they happen.
    {
        let input = Tensor::from_vec_col_major(shape, values.clone()).unwrap();
        let mut output =
            Tensor::from_vec_col_major(shape, vec![Complex64::new(0.0, 0.0); count]).unwrap();
        let mut fresh = CpuEngine::serial();
        let (_, _, largest) = measure(|| {
            FftExecutor::default()
                .fftn_into(
                    &input,
                    &FftnOptions::default(),
                    &mut fresh,
                    Dest::overwrite(&mut output),
                )
                .unwrap();
        });
        assert!(largest >= payload, "control saw no staging ({largest} B)");
    }
    for (width, engine) in engines.iter_mut().enumerate() {
        for axes in [vec![0], vec![0, 1, 2], vec![1, 2], vec![2, 0]] {
            let options = FftnOptions::default().axes(axes.clone());
            let label = format!("engine {width}, axes {axes:?}");

            // Cold call: plans and per-job lane scratch only.
            let mut storage = values.clone();
            let mut executor = FftExecutor::default();
            let call =
                |executor: &mut FftExecutor, storage: &mut [Complex64], engine: &mut CpuEngine| {
                    let view =
                        TypedTensorViewMut::from_slice(shape, [1, 64, 2048], 0, storage).unwrap();
                    executor
                        .fftn_in_place(
                            TypedTensorWrite::from_view(view).into_tensor_write(),
                            &options,
                            engine,
                        )
                        .unwrap();
                };
            let (cold_count, cold_bytes, cold_largest) =
                measure(|| call(&mut executor, &mut storage, engine));
            eprintln!(
                "{label}: cold {cold_count} allocations, {cold_bytes} B total, largest {cold_largest} B (payload {payload} B)"
            );
            assert!(
                cold_largest < payload / 8,
                "{label}: a cold in-place call requested {cold_largest} B (payload {payload} B)"
            );
            assert!(
                cold_bytes < payload / 2,
                "{label}: a cold in-place call requested {cold_bytes} B in total (payload {payload} B)"
            );

            // Warmed calls: nothing that scales with the data.
            for _ in 0..3 {
                call(&mut executor, &mut storage, engine);
            }
            let (warm_count, warm_bytes, warm_largest) = measure(|| {
                for _ in 0..8 {
                    call(&mut executor, &mut storage, engine);
                }
            });
            eprintln!(
                "{label}: 8 warmed calls, {warm_count} allocations, {warm_bytes} B total, largest {warm_largest} B"
            );
            assert_eq!(
                (warm_count, warm_largest),
                (0, 0),
                "{label}: warmed calls allocated"
            );

            // The owned-tensor form shares the path.
            let mut owned = Tensor::from_vec_col_major(shape, values.clone()).unwrap();
            executor
                .fftn_in_place(TensorWrite::from_tensor(&mut owned), &options, engine)
                .unwrap();
            let (_, _, owned_largest) = measure(|| {
                executor
                    .ifftn_in_place(TensorWrite::from_tensor(&mut owned), &options, engine)
                    .unwrap();
            });
            assert!(
                owned_largest < payload / 8,
                "{label}: owned ifftn requested {owned_largest} B"
            );
        }
    }
}
