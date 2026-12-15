use std::num::NonZeroUsize;
use std::sync::Arc;

use num_complex::Complex64;
use tenferro_cpu::CpuEngine;
use tenferro_gpu::cuda::{download_tensor, upload_tensor, CudaDeviceId, CudaEngine};
use tenferro_runtime::{
    ExecutionEngine, ExtensionCacheKey, ExtensionCacheLimits, ExtensionCacheSelector,
    ExtensionCacheStore,
};
use tenferro_tensor::{ErrorKind, Tensor, TensorWrite};

use super::super::error::{into_tensor_error, CudaFftError};
use super::super::in_place::{execute_c2c_with_limit, retain_within_limit, AxisLines};
use crate::{FftExecutor, FftNorm, FftOperation, FftnOptions};

#[test]
fn axis_lines_visit_every_element_once_for_first_middle_and_last_axes() {
    for shape in [
        vec![7],
        vec![4, 3],
        vec![2, 3, 5],
        vec![5, 3, 2],
        vec![1, 4, 1],
        vec![2, 1, 3, 2],
    ] {
        let elements: usize = shape.iter().product();
        for axis in 0..shape.len() {
            let lines = AxisLines::new("fftn_in_place", &shape, axis).unwrap();
            let stride: usize = shape[..axis].iter().product();
            assert_eq!((lines.n, lines.stride), (shape[axis], stride));
            assert!(lines.batch >= lines.blocks, "{shape:?} axis {axis}");
            let mut visits = vec![0; elements];
            for block in 0..lines.blocks {
                for line in 0..lines.batch {
                    let first = block * lines.block_dist + line * lines.dist;
                    // A line starts at index zero of its own axis.
                    assert_eq!(first / stride % shape[axis], 0, "{shape:?} axis {axis}");
                    for index in 0..lines.n {
                        visits[first + index * lines.stride] += 1;
                    }
                }
            }
            assert_eq!(visits, vec![1; elements], "{shape:?} axis {axis}");
        }
    }
}

#[test]
fn a_work_area_refusal_is_unsupported_and_keeps_its_typed_source() {
    let error = into_tensor_error(
        "fftn_in_place",
        CudaFftError::WorkAreaLimit {
            n: 11,
            required: 4096,
            limit: 1024,
        },
    );
    assert_eq!(error.kind(), ErrorKind::Unsupported);
    let message = error.to_string();
    for part in ["length 11", "4096-byte", "1024-byte limit"] {
        assert!(message.contains(part), "{message}");
    }
    let source = std::error::Error::source(&error)
        .and_then(|source| source.downcast_ref::<CudaFftError>())
        .unwrap();
    assert!(
        matches!(
            source,
            CudaFftError::WorkAreaLimit {
                n: 11,
                required: 4096,
                limit: 1024
            }
        ),
        "{source:?}"
    );
}

#[test]
fn a_plan_above_the_byte_limit_is_not_cached_and_evicts_nothing() {
    let limit = NonZeroUsize::new(100).unwrap();
    let mut store = ExtensionCacheStore::with_limits(
        ExtensionCacheLimits::default().with_max_retained_bytes(limit),
    );
    let key = |discriminator| ExtensionCacheKey::new("test.fft", "plans", discriminator);
    retain_within_limit(&mut store, key(0), &Arc::new(0_u8), 40);
    retain_within_limit(&mut store, key(1), &Arc::new(1_u8), 101);
    let stats = store.stats(ExtensionCacheSelector::All);
    assert_eq!(
        (stats.entries, stats.retained_bytes, stats.evictions),
        (1, 40, 0)
    );
    assert!(store.get::<Arc<u8>>(&key(0)).is_some());

    // A plan that fits on its own competes by recency, as before.
    retain_within_limit(&mut store, key(2), &Arc::new(2_u8), 100);
    let stats = store.stats(ExtensionCacheSelector::All);
    assert_eq!(
        (stats.entries, stats.retained_bytes, stats.evictions),
        (1, 100, 1)
    );
    assert!(store.get::<Arc<u8>>(&key(2)).is_some());
}

fn grid(shape: &[usize]) -> Tensor {
    let elements: usize = shape.iter().product();
    let values = (0..elements)
        .map(|i| Complex64::new((i as f64 * 0.37).sin(), (i as f64 * 0.11).cos()))
        .collect();
    Tensor::from_vec_col_major(shape.to_vec(), values).unwrap()
}

/// The limit is lowered here, so that a small batch is split on the device. A
/// prime length needs a large work area per line.
#[test]
#[ignore = "requires CUDA cuFFT hardware and library"]
fn a_split_batch_matches_the_cpu_and_an_oversized_line_writes_nothing() {
    const PRIME: usize = 2053;
    let mut engine = CudaEngine::open(CudaDeviceId::from_ordinal(0)).unwrap();
    let mut cpu = CpuEngine::serial();
    // One line of 2053 C64 elements is 32848 bytes; its work area is about 8
    // times that, so 1 MiB holds a few of the 7 lines and leaves a remainder.
    for (shape, axis) in [
        (vec![PRIME, 7], 0_usize),
        (vec![7, PRIME], 1),
        (vec![2, PRIME, 7], 1),
    ] {
        let host = grid(&shape);
        let mut data = upload_tensor(engine.runtime(), &host).unwrap();
        execute_c2c_with_limit(
            &mut engine,
            &mut TensorWrite::from_tensor(&mut data),
            &[axis],
            FftOperation::C2cForward,
            FftNorm::Backward,
            "fftn_in_place",
            1 << 20,
        )
        .unwrap();
        let actual = download_tensor(engine.runtime(), &data).unwrap();

        let mut expected = host.duplicate().unwrap();
        FftExecutor::default()
            .fftn_in_place(
                TensorWrite::from_tensor(&mut expected),
                &FftnOptions::default().axes(vec![axis as isize]),
                &mut cpu,
            )
            .unwrap();
        for (a, b) in actual
            .as_slice::<Complex64>()
            .unwrap()
            .iter()
            .zip(expected.as_slice::<Complex64>().unwrap())
        {
            assert!((a - b).norm() < 1e-9, "{shape:?} axis {axis}: {a} vs {b}");
        }
    }
    // A shrunk plan and a remainder for each of the three layouts.
    let store = engine.take_extension_caches();
    let entries = store.stats(ExtensionCacheSelector::All).entries;
    engine.restore_extension_caches(store);
    assert!(entries >= 6, "{entries} plans do not show a split batch");

    // The first axis fits under the limit and the second does not: the refusal
    // comes before the first axis is transformed.
    let host = grid(&[4, PRIME]);
    let mut data = upload_tensor(engine.runtime(), &host).unwrap();
    let error = execute_c2c_with_limit(
        &mut engine,
        &mut TensorWrite::from_tensor(&mut data),
        &[0, 1],
        FftOperation::C2cForward,
        FftNorm::Backward,
        "fftn_in_place",
        64 << 10,
    )
    .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Unsupported, "{error}");
    assert_eq!(
        download_tensor(engine.runtime(), &data)
            .unwrap()
            .as_slice::<Complex64>()
            .unwrap(),
        host.as_slice::<Complex64>().unwrap()
    );
}
