//! CUDA runtime checks of the overwrite destinations of `eig`, `eigvals`, `det`, `slogdet` and
//! `norm` (#3365): the owned destination entries answer like their allocating entries, a
//! read-only final destination is refused before any earlier destination is written, and the
//! unsupported `eig_into` / `eigvals_into` entries leave their destinations untouched.
//!
//! Hardware-gated (`#[ignore]`).

use super::*;
use tenferro_gpu::cuda::dlpack::{ReadyOn, K_DL_FLOAT};
use tenferro_linalg::{Eig, KeepDims, NormOptions, NormOrd, Slogdet};
use tenferro_tensor::{AxisVec, Dest, Error, TensorRead};

#[path = "dlpack_producer.rs"]
mod dlpack_producer;
use dlpack_producer::Producer;

fn upload_filled_f64(backend: &CudaEngine, shape: &[usize], value: f64) -> Tensor {
    let len = shape.iter().product();
    upload(backend, &tensor_f64(shape.to_vec(), vec![value; len]))
}

fn upload_filled_c64(backend: &CudaEngine, shape: &[usize], value: Complex64) -> Tensor {
    let len = shape.iter().product();
    upload(backend, &tensor_c64(shape.to_vec(), vec![value; len]))
}

#[test]
#[ignore = "requires CUDA"]
fn cuda_det_into_matches_allocating_for_real_and_batched_complex() {
    assert!(gpu_available(), "CUDA test requires an available device");
    let mut gpu = gpu_backend();

    let host = tensor_f64(vec![2, 2], vec![3.0, 0.0, 0.0, 2.0]);
    let input = upload(&gpu, &host);
    let want = input.det(&mut gpu).expect("det");
    let mut out = upload_filled_f64(&gpu, &[], 7.5);
    input
        .det_into(&mut gpu, Dest::overwrite(&mut out))
        .expect("det_into");
    let got = download(&gpu, &out);
    assert_tensor_close(&got, &download(&gpu, &want), 1.0e-11);
    assert_tensor_close(&got, &tensor_f64(vec![], vec![6.0]), 1.0e-11);

    // Batched complex det goes through `convert_read` on the CUDA engine.
    let batched = tensor_c64(
        vec![2, 2, 2],
        vec![
            Complex64::new(0.0, 1.0),
            Complex64::new(0.0, 0.0),
            Complex64::new(0.0, 0.0),
            Complex64::new(2.0, 0.0),
            Complex64::new(-3.0, 0.0),
            Complex64::new(0.0, 0.0),
            Complex64::new(0.0, 0.0),
            Complex64::new(1.0, 1.0),
        ],
    );
    let input = upload(&gpu, &batched);
    let want = input.det(&mut gpu).expect("batched complex det");
    let mut out = upload_filled_c64(&gpu, &[2], Complex64::new(7.5, -1.0));
    input
        .det_into(&mut gpu, Dest::overwrite(&mut out))
        .expect("batched complex det_into");
    let got = download(&gpu, &out);
    assert_tensor_close(&got, &download(&gpu, &want), 1.0e-11);
    assert_tensor_close(
        &got,
        &tensor_c64(
            vec![2],
            vec![Complex64::new(0.0, 2.0), Complex64::new(-3.0, -3.0)],
        ),
        1.0e-11,
    );
}

#[test]
#[ignore = "requires CUDA"]
fn cuda_slogdet_into_matches_allocating_and_refuses_a_read_only_log_abs_det() {
    assert!(gpu_available(), "CUDA test requires an available device");
    let mut gpu = gpu_backend();

    let host = tensor_c64(
        vec![2, 2],
        vec![
            Complex64::new(0.0, 1.0),
            Complex64::new(0.0, 0.0),
            Complex64::new(0.0, 0.0),
            Complex64::new(2.0, 0.0),
        ],
    );
    let input = upload(&gpu, &host);
    let want = input.slogdet(&mut gpu).expect("slogdet");
    let mut sign = upload_filled_c64(&gpu, &[], Complex64::new(7.5, -1.0));
    let mut log_abs_det = upload_filled_f64(&gpu, &[], 7.5);
    input
        .slogdet_into(
            &mut gpu,
            Slogdet {
                sign: Dest::overwrite(&mut sign),
                log_abs_det: Dest::overwrite(&mut log_abs_det),
            },
        )
        .expect("slogdet_into");
    assert_tensor_close(&download(&gpu, &sign), &download(&gpu, &want.sign), 1.0e-11);
    assert_tensor_close(
        &download(&gpu, &log_abs_det),
        &download(&gpu, &want.log_abs_det),
        1.0e-11,
    );

    // A read-only `log_abs_det` is refused before the writable `sign` is touched.
    let real_host = tensor_f64(vec![2, 2], vec![2.0, 0.0, 0.0, 3.0]);
    let real_input = upload(&gpu, &real_host);
    let mut sign = upload_filled_f64(&gpu, &[], 7.5);
    let producer = Producer::new(gpu.runtime());
    let address = producer.alloc(&[9.5_f64]);
    let descriptor = producer.describe(address, K_DL_FLOAT, 64, &[]);
    let (mut read_only_log, lease) = gpu
        .import_dlpack(descriptor, ReadyOn::synchronized())
        .expect("import read-only scalar");
    let error = real_input
        .slogdet_into(
            &mut gpu,
            Slogdet {
                sign: Dest::overwrite(&mut sign),
                log_abs_det: Dest::overwrite(&mut read_only_log),
            },
        )
        .expect_err("read-only log_abs_det");
    assert!(
        matches!(error, Error::ReadOnlyStorage { op: "slogdet_into" }),
        "{error}"
    );
    assert_tensor_close(&download(&gpu, &sign), &tensor_f64(vec![], vec![7.5]), 0.0);

    drop(read_only_log);
    gpu.runtime().synchronize().expect("synchronize");
    assert!(lease.released());
    assert_eq!(producer.drain(), [address]);
    producer.free(address);
}

#[test]
#[ignore = "requires CUDA"]
fn cuda_norm_into_matches_allocating_for_real_and_complex_inputs() {
    assert!(gpu_available(), "CUDA test requires an available device");
    let mut gpu = gpu_backend();

    let host = tensor_f64(vec![2, 3], vec![3.0, 4.0, 0.0, 2.0, -1.0, 0.0]);
    let input = upload(&gpu, &host);
    let options = NormOptions::default()
        .ord(NormOrd::P(2.0))
        .axes(Some([0].into_iter().collect::<AxisVec>()))
        .keep_dims(KeepDims::Yes);
    let want = input.norm_with(&options, &mut gpu).expect("norm_with");
    let mut out = upload_filled_f64(&gpu, &[1, 3], 7.5);
    input
        .norm_into(&options, &mut gpu, Dest::overwrite(&mut out))
        .expect("norm_into");
    let got = download(&gpu, &out);
    assert_tensor_close(&got, &download(&gpu, &want), 1.0e-11);
    assert_tensor_close(&got, &tensor_f64(vec![1, 3], vec![5.0, 2.0, 1.0]), 1.0e-11);

    let complex = tensor_c64(
        vec![2],
        vec![Complex64::new(3.0, 4.0), Complex64::new(0.0, -5.0)],
    );
    let input = upload(&gpu, &complex);
    let options = NormOptions::default().axes(Some(AxisVec::new()));
    let want = input.norm_with(&options, &mut gpu).expect("complex norm");
    let mut out = upload_filled_f64(&gpu, &[2], 7.5);
    input
        .norm_into(&options, &mut gpu, Dest::overwrite(&mut out))
        .expect("complex norm_into");
    let got = download(&gpu, &out);
    assert_tensor_close(&got, &download(&gpu, &want), 1.0e-11);
    assert_tensor_close(&got, &tensor_f64(vec![2], vec![5.0, 5.0]), 1.0e-11);
}

#[test]
#[ignore = "requires CUDA"]
fn cuda_eig_into_and_eigvals_into_are_refused_without_writing() {
    assert!(gpu_available(), "CUDA test requires an available device");
    let mut gpu = gpu_backend();
    let input = upload(&gpu, &tensor_f64(vec![2, 2], vec![1.0, 2.0, -2.0, 1.0]));
    let sentinel = Complex64::new(7.5, -2.25);

    let mut values = upload_filled_c64(&gpu, &[2], sentinel);
    let mut vectors = upload_filled_c64(&gpu, &[2, 2], sentinel);
    let error = input
        .eig_into(
            &mut gpu,
            Eig {
                values: Dest::overwrite(&mut values),
                vectors: Dest::overwrite(&mut vectors),
            },
        )
        .expect_err("eig_into on CUDA");
    assert!(matches!(error, Error::Unsupported { .. }), "{error}");
    assert_eq!(
        download(&gpu, &values).as_slice::<Complex64>().unwrap(),
        &[sentinel; 2]
    );
    assert_eq!(
        download(&gpu, &vectors).as_slice::<Complex64>().unwrap(),
        &[sentinel; 4]
    );

    let mut only_values = upload_filled_c64(&gpu, &[2], sentinel);
    let error = TensorRead::from_tensor(&input)
        .eigvals_into(&mut gpu, Dest::overwrite(&mut only_values))
        .expect_err("eigvals_into on CUDA");
    assert!(matches!(error, Error::Unsupported { .. }), "{error}");
    assert_eq!(
        download(&gpu, &only_values)
            .as_slice::<Complex64>()
            .unwrap(),
        &[sentinel; 2]
    );
}
