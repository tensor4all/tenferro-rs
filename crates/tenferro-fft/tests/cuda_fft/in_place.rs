//! In-place C2C transforms of device buffers (#3025).

use num_complex::{Complex32, Complex64};
use tenferro_cpu::CpuEngine;
use tenferro_fft::{FftExecutor, FftNorm, FftOptions, FftnOptions};
use tenferro_gpu::cuda::CudaEngine;
use tenferro_runtime::Tensor;
use tenferro_tensor::{Dest, ErrorKind, TensorWrite, TypedTensorWrite};

use crate::common::{assert_host_close, complex_f32, complex_f64, real_f64};
use crate::support;

/// Transform a device copy of `host` in place, and compare it with the CPU
/// in-place result and with the out-of-place CUDA result.
fn check_parity(
    executor: &mut FftExecutor,
    cpu: &mut CpuEngine,
    cuda: &mut CudaEngine,
    host: &Tensor,
    options: &FftnOptions,
    inverse: bool,
    tolerance: f64,
) {
    let input = support::upload_cuda(cuda, host);
    let mut data = support::upload_cuda(cuda, host);
    let mut into = cuda.alloc_output(host.dtype(), host.shape()).unwrap();
    let mut expected = host.duplicate().unwrap();
    let write = TensorWrite::from_tensor(&mut data);
    let dest = Dest::Overwrite(TensorWrite::from_tensor(&mut into));
    let cpu_write = TensorWrite::from_tensor(&mut expected);
    if inverse {
        executor.ifftn_in_place(write, options, cuda).unwrap();
        executor.ifftn_into(&input, options, cuda, dest).unwrap();
        executor.ifftn_in_place(cpu_write, options, cpu).unwrap();
    } else {
        executor.fftn_in_place(write, options, cuda).unwrap();
        executor.fftn_into(&input, options, cuda, dest).unwrap();
        executor.fftn_in_place(cpu_write, options, cpu).unwrap();
    }
    support::assert_cuda_resident(&data, cuda.runtime().allocation_domain_id());
    let actual = support::download_cuda(cuda, &data).unwrap();
    assert_host_close(&actual, &expected, tolerance);
    assert_host_close(
        &actual,
        &support::download_cuda(cuda, &into).unwrap(),
        tolerance,
    );
}

#[test]
#[ignore = "requires CUDA cuFFT hardware and library"]
fn cuda_in_place_matches_cpu_and_into_for_every_axis_selection() {
    let mut cuda = support::cuda_engine();
    let mut cpu = CpuEngine::serial();
    let mut executor = FftExecutor::default();
    let cases: [(&[usize], &[isize]); 12] = [
        (&[12], &[]),
        (&[1], &[]),
        (&[6, 5], &[0]),
        (&[6, 5], &[1]),
        (&[4, 3, 10], &[1]),
        (&[10, 3, 4], &[1]),
        // Noncontiguous and unordered selections.
        (&[4, 3, 5], &[0, 2]),
        (&[4, 3, 5], &[-1, 0]),
        (&[4, 1, 5], &[]),
        (&[1, 7, 1], &[]),
        (&[2, 3, 1, 4, 5], &[3, 1]),
        (&[8, 6, 5], &[]),
    ];
    for (shape, axes) in cases {
        for norm in [FftNorm::Backward, FftNorm::Forward, FftNorm::Ortho] {
            let options = FftnOptions::default().axes(axes.to_vec()).norm(norm);
            for inverse in [false, true] {
                let host = complex_f32(shape, 0.5);
                check_parity(
                    &mut executor,
                    &mut cpu,
                    &mut cuda,
                    &host,
                    &options,
                    inverse,
                    1.0e-4,
                );
                let host = complex_f64(shape, 0.25);
                check_parity(
                    &mut executor,
                    &mut cpu,
                    &mut cuda,
                    &host,
                    &options,
                    inverse,
                    1.0e-11,
                );
            }
        }
    }
}

#[test]
#[ignore = "requires CUDA cuFFT hardware and library"]
fn cuda_single_axis_in_place_round_trips() {
    let mut cuda = support::cuda_engine();
    let mut cpu = CpuEngine::serial();
    let mut executor = FftExecutor::default();
    let host = complex_f64(&[3, 8, 2], 0.5);
    let options = FftOptions::default().axis(1);
    let mut data = support::upload_cuda(&cuda, &host);
    executor
        .fft_in_place(TensorWrite::from_tensor(&mut data), &options, &mut cuda)
        .unwrap();
    let mut expected = host.duplicate().unwrap();
    executor
        .fft_in_place(TensorWrite::from_tensor(&mut expected), &options, &mut cpu)
        .unwrap();
    assert_host_close(
        &support::download_cuda(&cuda, &data).unwrap(),
        &expected,
        1.0e-12,
    );
    executor
        .ifft_in_place(TensorWrite::from_tensor(&mut data), &options, &mut cuda)
        .unwrap();
    assert_host_close(
        &support::download_cuda(&cuda, &data).unwrap(),
        &host,
        1.0e-12,
    );
}

#[test]
#[ignore = "requires CUDA cuFFT hardware and library"]
fn cuda_in_place_view_leaves_the_rest_of_its_allocation_unchanged() {
    let mut cuda = support::cuda_engine();
    let mut cpu = CpuEngine::serial();
    let mut executor = FftExecutor::default();
    let options = FftnOptions::default();
    let host = complex_f32(&[4, 3, 2], 0.5);
    let mut expected = host.duplicate().unwrap();
    executor
        .ifftn_in_place(TensorWrite::from_tensor(&mut expected), &options, &mut cpu)
        .unwrap();
    let expected = expected.as_slice::<Complex32>().unwrap();

    const BEFORE: usize = 5;
    const AFTER: usize = 3;
    let sentinel = Complex32::new(-77.0, 33.0);
    // The second shape is above the rank a strided kernel takes by value.
    let mut wide = vec![1; 24];
    wide.extend([4, 3, 2]);
    for shape in [vec![4, 3, 2], wide] {
        let mut values = vec![sentinel; BEFORE];
        values.extend_from_slice(host.as_slice::<Complex32>().unwrap());
        values.extend([sentinel; AFTER]);
        let root = Tensor::from_vec_col_major([values.len()], values).unwrap();
        let mut root = support::upload_cuda(&cuda, &root);
        let mut strides = Vec::new();
        let mut stride = 1;
        for &extent in &shape {
            strides.push(stride);
            stride *= extent as isize;
        }
        let view = root
            .as_typed_mut::<Complex32>()
            .unwrap()
            .backend_region_view_mut(shape, strides, BEFORE as isize)
            .unwrap();
        executor
            .ifftn_in_place(
                TypedTensorWrite::from_view(view).into_tensor_write(),
                &options,
                &mut cuda,
            )
            .unwrap();
        let actual = support::download_cuda(&cuda, &root).unwrap();
        let actual = actual.as_slice::<Complex32>().unwrap();
        assert!(actual[..BEFORE].iter().all(|value| *value == sentinel));
        assert!(actual[BEFORE + expected.len()..]
            .iter()
            .all(|value| *value == sentinel));
        for (a, b) in actual[BEFORE..].iter().zip(expected) {
            assert!((a - b).norm() < 1e-5, "{a} vs {b}");
        }
    }
}

#[test]
#[ignore = "requires CUDA cuFFT hardware and library"]
fn cuda_in_place_refusals_leave_data_unchanged_and_plan_nothing() {
    let mut cuda = support::cuda_engine();
    let mut executor = FftExecutor::default();
    let host = complex_f64(&[4, 3], 0.5);
    let original = host.as_slice::<Complex64>().unwrap().to_vec();

    let mut data = support::upload_cuda(&cuda, &host);
    for options in [
        FftnOptions::default().axes(vec![2]),
        FftnOptions::default().axes(vec![0, -2]),
        FftnOptions::default().shape(Some(vec![4, 5])),
    ] {
        let error = executor
            .fftn_in_place(TensorWrite::from_tensor(&mut data), &options, &mut cuda)
            .unwrap_err();
        assert!(matches!(error.kind(), ErrorKind::Validation(_)), "{error}");
    }
    // Every other element: not a compact buffer.
    let view = data
        .as_typed_mut::<Complex64>()
        .unwrap()
        .backend_region_view_mut(vec![6], vec![2], 0)
        .unwrap();
    let error = executor
        .fftn_in_place(
            TypedTensorWrite::from_view(view).into_tensor_write(),
            &FftnOptions::default(),
            &mut cuda,
        )
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Unsupported, "{error}");
    let unchanged = support::download_cuda(&cuda, &data).unwrap();
    assert_eq!(unchanged.as_slice::<Complex64>().unwrap(), original);

    // Host and foreign-runtime buffers are refused, never transferred.
    let mut on_host = host.duplicate().unwrap();
    let error = executor
        .fftn_in_place(
            TensorWrite::from_tensor(&mut on_host),
            &FftnOptions::default(),
            &mut cuda,
        )
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::RuntimeState, "{error}");
    assert_eq!(on_host.as_slice::<Complex64>().unwrap(), original);
    let owner = support::cuda_engine();
    let mut foreign = support::upload_cuda(&owner, &host);
    let error = executor
        .fftn_in_place(
            TensorWrite::from_tensor(&mut foreign),
            &FftnOptions::default(),
            &mut cuda,
        )
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::RuntimeState, "{error}");
    let unchanged = support::download_cuda(&owner, &foreign).unwrap();
    assert_eq!(unchanged.as_slice::<Complex64>().unwrap(), original);

    let mut real = support::upload_cuda(&cuda, &real_f64(&[4], 0.5));
    assert!(executor
        .fftn_in_place(
            TensorWrite::from_tensor(&mut real),
            &FftnOptions::default(),
            &mut cuda,
        )
        .is_err());
    // An unselected zero extent leaves nothing to transform.
    let empty = Tensor::from_vec_col_major([0, 3], Vec::<Complex64>::new()).unwrap();
    let mut empty = support::upload_cuda(&cuda, &empty);
    executor
        .fft_in_place(
            TensorWrite::from_tensor(&mut empty),
            &FftOptions::default(),
            &mut cuda,
        )
        .unwrap();
    assert_eq!(support::engine_cache_stats(&mut cuda).entries, 0);
}

#[test]
#[ignore = "requires CUDA cuFFT hardware and library"]
fn cuda_in_place_refuses_an_imported_buffer() {
    use tenferro_gpu::cuda::dlpack::{ReadyOn, K_DL_COMPLEX};

    let mut cuda = support::cuda_engine();
    let producer = crate::dlpack_producer::Producer::new(cuda.runtime());
    let host = complex_f64(&[4, 3], 0.5);
    let original = host.as_slice::<Complex64>().unwrap().to_vec();
    let address = producer.alloc(&original);
    let descriptor = producer.describe(address, K_DL_COMPLEX, 128, &[4, 3]);
    let (mut imported, _) = cuda
        .import_dlpack(descriptor, ReadyOn::synchronized())
        .unwrap();

    let error = FftExecutor::default()
        .fftn_in_place(
            TensorWrite::from_tensor(&mut imported),
            &FftnOptions::default(),
            &mut cuda,
        )
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::RuntimeState, "{error}");
    assert_eq!(producer.read::<Complex64>(address, 12), original);

    drop(imported);
    cuda.runtime().synchronize().unwrap();
    assert_eq!(producer.drain(), [address]);
    producer.free(address);
}

#[test]
#[ignore = "requires CUDA cuFFT hardware and library"]
fn cuda_in_place_plans_are_reused_and_separate_from_out_of_place_plans() {
    let mut cuda = support::cuda_engine();
    let mut executor = FftExecutor::default();
    let options = FftOptions::default();
    // One axis, so the in-place and the out-of-place plan have equal geometry.
    let host = complex_f64(&[4, 8], 0.5);
    let input = support::upload_cuda(&cuda, &host);
    let mut data = support::upload_cuda(&cuda, &host);
    executor.fft_with(&input, &options, &mut cuda).unwrap();
    assert_eq!(support::engine_cache_stats(&mut cuda).entries, 1);
    for _ in 0..2 {
        executor
            .fft_in_place(TensorWrite::from_tensor(&mut data), &options, &mut cuda)
            .unwrap();
    }
    let stats = support::engine_cache_stats(&mut cuda);
    assert_eq!((stats.entries, stats.hits, stats.misses), (2, 1, 2));
}

/// The tables of a large prime length exceed the engine's byte limit, so the
/// plan serves its call only and leaves the cached plans alone.
#[test]
#[ignore = "requires CUDA cuFFT hardware and library"]
fn cuda_in_place_plans_with_large_device_tables_are_not_retained() {
    let mut cuda = support::cuda_engine();
    let mut executor = FftExecutor::default();
    let options = FftOptions::default();
    let mut transform = |cuda: &mut CudaEngine, length: usize| {
        let mut data = support::upload_cuda(cuda, &complex_f64(&[length], 0.5));
        executor
            .fft_in_place(TensorWrite::from_tensor(&mut data), &options, cuda)
            .unwrap();
    };
    transform(&mut cuda, 1024);
    let before = support::engine_cache_stats(&mut cuda);
    assert_eq!(before.entries, 1);
    assert!(before.retained_bytes >= 2 << 20, "{before:?}");

    transform(&mut cuda, 1_000_003);
    let after = support::engine_cache_stats(&mut cuda);
    assert_eq!(
        (after.entries, after.retained_bytes, after.evictions),
        (1, before.retained_bytes, 0)
    );
}

/// The allocator keeps what it has reserved, so the growth of the reservation
/// bounds every device allocation a call made, scratch included.
#[test]
#[ignore = "requires CUDA cuFFT hardware and library"]
fn cuda_in_place_reserves_no_grid_sized_scratch() {
    let mut cuda = support::cuda_engine();
    let mut executor = FftExecutor::default();
    let options = FftnOptions::default();
    let host = complex_f64(&[256, 256, 128], 0.5);
    let grid_bytes = (256 * 256 * 128 * std::mem::size_of::<Complex64>()) as u64;
    let mut data = support::upload_cuda(&cuda, &host);
    let reserved = |cuda: &CudaEngine| cuda.runtime().stats().unwrap().pool_reserved_bytes;

    let before = reserved(&cuda);
    executor
        .fftn_in_place(TensorWrite::from_tensor(&mut data), &options, &mut cuda)
        .unwrap();
    let in_place = reserved(&cuda) - before;
    assert!(
        in_place < grid_bytes / 2,
        "in-place FFT reserved {in_place} bytes for a {grid_bytes}-byte grid"
    );

    // The same measure does see a grid-sized allocation.
    let output = executor.fftn_with(&data, &options, &mut cuda).unwrap();
    let out_of_place = reserved(&cuda) - before;
    assert!(
        out_of_place >= grid_bytes,
        "out-of-place FFT reserved only {out_of_place} bytes"
    );
    drop(output);
    println!("grid {grid_bytes} in_place {in_place} out_of_place {out_of_place}");
}
