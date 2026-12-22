use super::super::{svd_typed, svd_values_typed, take_svd_launch_counts, LinalgScalar, SvdDriver};
use num_complex::{Complex32, Complex64};
use tenferro_gpu::cuda::{upload_tensor, CudaDeviceId, CudaEngine};
use tenferro_tensor::Tensor;

fn check_launches<T: LinalgScalar>(
    engine: &mut CudaEngine,
    shape: [usize; 3],
    driver: SvdDriver,
    expected: (usize, usize),
) {
    let [m, n, b] = shape;
    let data = (0..m * n * b)
        .map(|i| {
            if i % m == (i / m) % n {
                T::one()
            } else {
                T::zero()
            }
        })
        .collect();
    let host = Tensor::from_vec_col_major(shape, data).unwrap();
    let device = upload_tensor(engine.runtime(), &host).unwrap();
    let input = device.as_typed::<T>().unwrap();
    let dtype = T::DATA_TYPE;
    // Only the private entry point accepts an explicit driver for full SVD.
    for full in [false, true] {
        svd_typed(engine, input, full, driver).unwrap();
        assert_eq!(
            take_svd_launch_counts(engine).unwrap(),
            expected,
            "svd full={full} {driver:?} {dtype:?} {shape:?}"
        );
    }
    svd_values_typed(engine, input, driver).unwrap();
    assert_eq!(
        take_svd_launch_counts(engine).unwrap(),
        expected,
        "svd_values {driver:?} {dtype:?} {shape:?}"
    );
}

#[test]
#[ignore = "requires CUDA; counts cuSOLVER launches on an isolated engine"]
fn cuda_svd_counts_batched_and_per_matrix_launches() {
    let mut engine = CudaEngine::open(CudaDeviceId::from_ordinal(0)).unwrap();
    for driver in [
        SvdDriver::Auto,
        SvdDriver::Fast,
        SvdDriver::Jacobi,
        SvdDriver::QrBased,
    ] {
        let expected = if driver == SvdDriver::QrBased {
            (0, 16)
        } else {
            (1, 0)
        };
        check_launches::<f64>(&mut engine, [16, 16, 16], driver, expected);
        check_launches::<f32>(&mut engine, [16, 16, 16], driver, expected);
        check_launches::<Complex64>(&mut engine, [16, 16, 16], driver, expected);
        let c32 = if driver == SvdDriver::Auto {
            (0, 16)
        } else {
            expected
        };
        check_launches::<Complex32>(&mut engine, [16, 16, 16], driver, c32);
    }
    for shape in [[16, 16, 1], [33, 33, 4], [16, 8, 4]] {
        check_launches::<f64>(&mut engine, shape, SvdDriver::Auto, (0, shape[2]));
    }
}
