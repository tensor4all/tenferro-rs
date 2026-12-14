//! In-place multi-axis FFTs (#2985) stage no whole grid. Counts every Rust
//! allocation, including lane-worker ones, through a counting global allocator
//! (the pattern of `into_allocations.rs`). Run this binary alone: its single
//! test keeps the harness and other cases out of the measurement window.
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use num_complex::Complex64;
use tenferro_cpu::CpuEngine;
use tenferro_fft::{DhtOptions, FftExecutor, FftnOptions, R2rKind, R2rNorm, R2rOptions};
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

    check_r2r_and_dht_allocations(&mut engines);
    #[cfg(feature = "fftw")]
    check_fftw_r2r_and_dht_allocations();
}

fn check_r2r_and_dht_allocations(engines: &mut [CpuEngine]) {
    // 1. Multi-job cold check & scratch independent of line count: `[32, 2048]`
    //    vs `[32, 4096]` on axis 0 with 4 workers.
    for (width, engine) in engines.iter_mut().enumerate() {
        let mut prev_cold_largest = None;
        for lines in [2048usize, 4096] {
            let shape = [32usize, lines];
            let count = shape[0] * shape[1];
            let payload = count * std::mem::size_of::<f64>();
            let init: Vec<f64> = (0..count).map(|i| (i % 17) as f64 - 8.0).collect();

            for (name, is_dht) in [("r2r_dct2", false), ("dht", true)] {
                let mut storage = init.clone();
                let mut executor = FftExecutor::default();
                let mut fresh_engine = if width == 0 {
                    CpuEngine::serial()
                } else {
                    let pool = tenferro_cpu::Pool::builder().threads(4).build().unwrap();
                    std::thread::sleep(std::time::Duration::from_millis(50));
                    CpuEngine::new(pool)
                };
                let dct_fwd = R2rOptions::default().kind(R2rKind::DctII).axis(0);
                let dht_fwd = DhtOptions::default().axis(0);
                let (cold_count, cold_bytes, cold_largest) = measure(|| {
                    let view =
                        TypedTensorViewMut::from_slice(shape, [1, 32], 0, &mut storage).unwrap();
                    let write = TypedTensorWrite::from_view(view).into_tensor_write();
                    if is_dht {
                        executor
                            .dht_in_place(write, &dht_fwd, &mut fresh_engine)
                            .unwrap();
                    } else {
                        executor
                            .r2r_in_place(write, &dct_fwd, &mut fresh_engine)
                            .unwrap();
                    }
                });
                eprintln!(
                    "{name} width={width} lines={lines}: cold {cold_count} allocs, {cold_bytes} B total, largest {cold_largest} B (payload {payload} B)"
                );
                assert!(
                    cold_largest < payload / 8,
                    "{name} width={width} lines={lines}: cold largest {cold_largest} B >= payload/8 ({payload} B)"
                );
                assert!(
                    cold_bytes < payload / 2,
                    "{name} width={width} lines={lines}: cold bytes {cold_bytes} B >= payload/2 ({payload} B)"
                );
                if !is_dht {
                    if let Some(first_largest) = prev_cold_largest {
                        assert_eq!(
                            cold_largest, first_largest,
                            "scratch grew with line count: {first_largest} B -> {cold_largest} B"
                        );
                    } else {
                        prev_cold_largest = Some(cold_largest);
                    }
                }
            }
        }

        // 2. Paired warmed 0-allocation checks up to rank 8 (including per-call view construction).
        let rank3_shape = [3usize, 32, 5];
        let rank3_strides = [1isize, 3, 96];
        let mut rank3_buf: Vec<f64> = (0..3 * 32 * 5).map(|i| (i % 13) as f64).collect();
        let rank8_shape = [2usize, 2, 2, 2, 2, 2, 2, 4];
        let rank8_strides = [1isize, 2, 4, 8, 16, 32, 64, 128];
        let mut rank8_buf: Vec<f64> = (0..512).map(|i| (i % 11) as f64).collect();

        let mut executor = FftExecutor::default();
        for (label, shape, strides, buf, axis) in [
            (
                "rank3 strided",
                &rank3_shape[..],
                &rank3_strides[..],
                &mut rank3_buf[..],
                1isize,
            ),
            (
                "rank8 strided",
                &rank8_shape[..],
                &rank8_strides[..],
                &mut rank8_buf[..],
                7isize,
            ),
        ] {
            let dct_fwd = R2rOptions::default().kind(R2rKind::DctII).axis(axis);
            let dct_inv = R2rOptions::default()
                .kind(R2rKind::DctIII)
                .axis(axis)
                .norm(R2rNorm::Inverse);
            let dht_fwd = DhtOptions::default().axis(axis);
            let dht_inv = DhtOptions::default().axis(axis).norm(R2rNorm::Inverse);

            // Warm both paired requests on the same executor and engine.
            for _ in 0..2 {
                let v = TypedTensorViewMut::from_slice(shape, strides, 0, buf).unwrap();
                executor
                    .r2r_in_place(
                        TypedTensorWrite::from_view(v).into_tensor_write(),
                        &dct_fwd,
                        engine,
                    )
                    .unwrap();
                let v = TypedTensorViewMut::from_slice(shape, strides, 0, buf).unwrap();
                executor
                    .r2r_in_place(
                        TypedTensorWrite::from_view(v).into_tensor_write(),
                        &dct_inv,
                        engine,
                    )
                    .unwrap();
                let v = TypedTensorViewMut::from_slice(shape, strides, 0, buf).unwrap();
                executor
                    .dht_in_place(
                        TypedTensorWrite::from_view(v).into_tensor_write(),
                        &dht_fwd,
                        engine,
                    )
                    .unwrap();
                let v = TypedTensorViewMut::from_slice(shape, strides, 0, buf).unwrap();
                executor
                    .dht_in_place(
                        TypedTensorWrite::from_view(v).into_tensor_write(),
                        &dht_inv,
                        engine,
                    )
                    .unwrap();
            }

            let (warm_count, warm_bytes, warm_largest) = measure(|| {
                for _ in 0..4 {
                    let v = TypedTensorViewMut::from_slice(shape, strides, 0, buf).unwrap();
                    executor
                        .r2r_in_place(
                            TypedTensorWrite::from_view(v).into_tensor_write(),
                            &dct_fwd,
                            engine,
                        )
                        .unwrap();
                    let v = TypedTensorViewMut::from_slice(shape, strides, 0, buf).unwrap();
                    executor
                        .r2r_in_place(
                            TypedTensorWrite::from_view(v).into_tensor_write(),
                            &dct_inv,
                            engine,
                        )
                        .unwrap();
                    let v = TypedTensorViewMut::from_slice(shape, strides, 0, buf).unwrap();
                    executor
                        .dht_in_place(
                            TypedTensorWrite::from_view(v).into_tensor_write(),
                            &dht_fwd,
                            engine,
                        )
                        .unwrap();
                    let v = TypedTensorViewMut::from_slice(shape, strides, 0, buf).unwrap();
                    executor
                        .dht_in_place(
                            TypedTensorWrite::from_view(v).into_tensor_write(),
                            &dht_inv,
                            engine,
                        )
                        .unwrap();
                }
            });
            eprintln!(
                "{label} width={width}: warmed paired r2r/dht {warm_count} allocs, {warm_bytes} B"
            );
            assert_eq!(
                (warm_count, warm_largest),
                (0, 0),
                "{label} width={width}: warmed paired r2r/dht allocated {warm_count} ({warm_bytes} B)"
            );
        }
    }
}

#[cfg(feature = "fftw")]
fn check_fftw_r2r_and_dht_allocations() {
    use std::num::NonZeroUsize;
    use tenferro_fft::{Fftw, FftwError, FftwPlanning};

    let directory = std::env::var_os("TENFERRO_TEST_FFTW_DIR");
    let loaded = match directory.as_deref() {
        Some(dir) => Fftw::load_from(
            std::path::Path::new(dir),
            FftwPlanning::Estimate,
            NonZeroUsize::MIN,
        ),
        None => Fftw::load(FftwPlanning::Estimate, NonZeroUsize::MIN),
    };
    let provider = match loaded {
        Ok(provider) => provider,
        Err(FftwError::Load { .. })
            if directory.is_none() && std::env::var_os("TENFERRO_TEST_REQUIRE_FFTW").is_none() =>
        {
            eprintln!("skipping FFTW in-place allocation check: libfftw3 not installed");
            return;
        }
        Err(error) => panic!("{error}"),
    };

    // Issue #3100 check 4: length-1 real DCT-II with FFTW on a fresh serial engine
    // and executor, warming ONLY that request (no length-2 pool seeding workaround).
    let mut fresh_engine = CpuEngine::serial();
    provider.install(&mut fresh_engine);
    let mut fresh_executor = FftExecutor::default();
    let opts_len1 = R2rOptions::default().kind(R2rKind::DctII).axis(0);
    let mut len1_buf = vec![1.5_f64; 4];
    for _ in 0..2 {
        let v = TypedTensorViewMut::from_slice([1, 4], [1, 1], 0, &mut len1_buf).unwrap();
        fresh_executor
            .r2r_in_place(
                TypedTensorWrite::from_view(v).into_tensor_write(),
                &opts_len1,
                &mut fresh_engine,
            )
            .unwrap();
    }
    let (warm_count, warm_bytes, warm_largest) = measure(|| {
        for _ in 0..8 {
            let v = TypedTensorViewMut::from_slice([1, 4], [1, 1], 0, &mut len1_buf).unwrap();
            fresh_executor
                .r2r_in_place(
                    TypedTensorWrite::from_view(v).into_tensor_write(),
                    &opts_len1,
                    &mut fresh_engine,
                )
                .unwrap();
        }
    });
    assert_eq!(
        (warm_count, warm_largest),
        (0, 0),
        "FFTW length-1 real DCT-II allocated after warm-up: {warm_count} ({warm_bytes} B)"
    );

    // Paired warmed 0-allocation check under FFTW on strided rank-3 and rank-8 views.
    let mut engine = CpuEngine::serial();
    provider.install(&mut engine);
    let mut executor = FftExecutor::default();
    let shape = [3usize, 32, 5];
    let strides = [1isize, 3, 96];
    let mut buf: Vec<f64> = (0..3 * 32 * 5).map(|i| (i % 13) as f64).collect();
    let dct_fwd = R2rOptions::default().kind(R2rKind::DctII).axis(1);
    let dct_inv = R2rOptions::default()
        .kind(R2rKind::DctIII)
        .axis(1)
        .norm(R2rNorm::Inverse);
    let dht_fwd = DhtOptions::default().axis(1);
    let dht_inv = DhtOptions::default().axis(1).norm(R2rNorm::Inverse);
    for _ in 0..2 {
        let v = TypedTensorViewMut::from_slice(shape, strides, 0, &mut buf).unwrap();
        executor
            .r2r_in_place(
                TypedTensorWrite::from_view(v).into_tensor_write(),
                &dct_fwd,
                &mut engine,
            )
            .unwrap();
        let v = TypedTensorViewMut::from_slice(shape, strides, 0, &mut buf).unwrap();
        executor
            .r2r_in_place(
                TypedTensorWrite::from_view(v).into_tensor_write(),
                &dct_inv,
                &mut engine,
            )
            .unwrap();
        let v = TypedTensorViewMut::from_slice(shape, strides, 0, &mut buf).unwrap();
        executor
            .dht_in_place(
                TypedTensorWrite::from_view(v).into_tensor_write(),
                &dht_fwd,
                &mut engine,
            )
            .unwrap();
        let v = TypedTensorViewMut::from_slice(shape, strides, 0, &mut buf).unwrap();
        executor
            .dht_in_place(
                TypedTensorWrite::from_view(v).into_tensor_write(),
                &dht_inv,
                &mut engine,
            )
            .unwrap();
    }
    let (warm_count, warm_bytes, warm_largest) = measure(|| {
        for _ in 0..4 {
            let v = TypedTensorViewMut::from_slice(shape, strides, 0, &mut buf).unwrap();
            executor
                .r2r_in_place(
                    TypedTensorWrite::from_view(v).into_tensor_write(),
                    &dct_fwd,
                    &mut engine,
                )
                .unwrap();
            let v = TypedTensorViewMut::from_slice(shape, strides, 0, &mut buf).unwrap();
            executor
                .r2r_in_place(
                    TypedTensorWrite::from_view(v).into_tensor_write(),
                    &dct_inv,
                    &mut engine,
                )
                .unwrap();
            let v = TypedTensorViewMut::from_slice(shape, strides, 0, &mut buf).unwrap();
            executor
                .dht_in_place(
                    TypedTensorWrite::from_view(v).into_tensor_write(),
                    &dht_fwd,
                    &mut engine,
                )
                .unwrap();
            let v = TypedTensorViewMut::from_slice(shape, strides, 0, &mut buf).unwrap();
            executor
                .dht_in_place(
                    TypedTensorWrite::from_view(v).into_tensor_write(),
                    &dht_inv,
                    &mut engine,
                )
                .unwrap();
        }
    });
    assert_eq!(
        (warm_count, warm_largest),
        (0, 0),
        "FFTW warmed paired r2r/dht allocated {warm_count} ({warm_bytes} B)"
    );
}
