//! CUDA runtime checks of the destination entries of #3364: `inv_into`, `lstsq_into` and
//! `pinv_into` answer like their allocating entries on owned and strided device destinations,
//! refuse a host destination untouched, and complete-pivot LU solve stays unsupported.
//!
//! Hardware-gated (`#[ignore]`).

use super::*;
use tenferro_linalg::NormOptions;
use tenferro_tensor::{AxisVec, Dest, Engine, TensorScalar, TensorWrite};

#[derive(Clone, Copy, Debug)]
enum Op {
    Inv,
    Lstsq,
    Pinv,
}

const OPS: [Op; 3] = [Op::Inv, Op::Lstsq, Op::Pinv];

impl Op {
    fn allocating(self, a: &Tensor, b: &Tensor, e: &mut dyn Engine) -> Tensor {
        match self {
            Op::Inv => a.inv(e),
            Op::Lstsq => a.lstsq(b, e),
            Op::Pinv => a.pinv(e),
        }
        .unwrap_or_else(|error| panic!("{self:?} allocating: {error}"))
    }

    fn into(
        self,
        a: &Tensor,
        b: &Tensor,
        e: &mut dyn Engine,
        out: TensorWrite<'_>,
    ) -> tenferro_tensor::Result<()> {
        let (a, b) = (TensorRead::from_tensor(a), TensorRead::from_tensor(b));
        let dest = Dest::overwrite(out);
        match self {
            Op::Inv => a.inv_into(e, dest),
            Op::Lstsq => a.lstsq_into(&b, e, dest),
            Op::Pinv => a.pinv_into(&PinvOptions::default(), e, dest),
        }
    }

    /// Host operands: square for the inverse, tall otherwise.
    fn operands<T: TensorScalar>(self, mk: fn(f64, f64) -> T) -> (Tensor, Tensor) {
        let make = |shape: Vec<usize>, values: &[f64]| {
            let data = values
                .iter()
                .enumerate()
                .map(|(k, &x)| mk(x, 0.25 * k as f64))
                .collect();
            Tensor::from_typed(TypedTensor::<T>::from_vec_col_major(shape, data).unwrap())
        };
        match self {
            Op::Inv => (
                make(vec![2, 2], &[4.0, 1.0, 2.0, 3.0]),
                make(vec![2, 1], &[1.0, 2.0]),
            ),
            Op::Lstsq | Op::Pinv => (
                make(vec![3, 2], &[4.0, 1.0, 0.5, 2.0, 3.0, -1.0]),
                make(vec![3, 2], &[1.0, 2.0, 3.0, -1.0, 0.5, 2.0]),
            ),
        }
    }
}

fn owned_destinations_match<T: TensorScalar>(mk: fn(f64, f64) -> T, tol: f64) {
    let mut gpu = gpu_backend();
    let mut cpu = cpu_backend();
    for op in OPS {
        let (a, b) = op.operands(mk);
        let reference = op.allocating(&a, &b, &mut cpu);
        let (device_a, device_b) = (upload(&gpu, &a), upload(&gpu, &b));
        let want = op.allocating(&device_a, &device_b, &mut gpu);
        let len = want.shape().iter().product();
        let poison = TypedTensor::<T>::from_vec_col_major(
            want.shape().to_vec(),
            vec![mk(f64::NAN, f64::NAN); len],
        )
        .unwrap();
        let mut out = upload(&gpu, &Tensor::from_typed(poison));
        op.into(
            &device_a,
            &device_b,
            &mut gpu,
            TensorWrite::from_tensor(&mut out),
        )
        .unwrap_or_else(|error| panic!("{op:?} into: {error}"));
        let out = download(&gpu, &out);
        assert_tensor_close(&out, &download(&gpu, &want), tol);
        assert_tensor_close(&out, &reference, tol);
        assert_tensor_close(&download(&gpu, &device_a), &a, 0.0);
        assert_tensor_close(&download(&gpu, &device_b), &b, 0.0);
    }
}

#[test]
#[ignore = "requires CUDA"]
fn cuda_solution_into_matches_the_allocating_entries() {
    assert!(gpu_available(), "CUDA test requires an available device");
    owned_destinations_match::<f32>(|re, _| re as f32, 1.0e-4);
    owned_destinations_match::<f64>(|re, _| re, 1.0e-11);
    owned_destinations_match::<Complex32>(|re, im| Complex32::new(re as f32, im as f32), 1.0e-4);
    owned_destinations_match::<Complex64>(Complex64::new, 1.0e-11);
}

/// A strided device destination receives the result and keeps the elements between its columns.
#[test]
#[ignore = "requires CUDA"]
fn cuda_solution_into_writes_a_strided_destination_and_keeps_its_guards() {
    assert!(gpu_available(), "CUDA test requires an available device");
    let mut gpu = gpu_backend();
    for op in OPS {
        let (a, b) = op.operands::<f64>(|re, _| re);
        let (device_a, device_b) = (upload(&gpu, &a), upload(&gpu, &b));
        let want = op.allocating(&device_a, &device_b, &mut gpu);
        let want = download(&gpu, &want);
        let (rows, cols) = (want.shape()[0], want.shape()[1]);
        let (offset, stride) = (1, rows + 2);
        let len = offset + stride * cols;
        let mut root = upload(&gpu, &tensor_f64(vec![len], vec![7.5; len]));
        {
            let view = root
                .as_typed_mut::<f64>()
                .unwrap()
                .backend_region_view_mut(
                    vec![rows, cols],
                    vec![1, stride as isize],
                    offset as isize,
                )
                .unwrap();
            op.into(
                &device_a,
                &device_b,
                &mut gpu,
                TensorWrite::from_view(tenferro_tensor::TensorViewMut::F64(view)),
            )
            .unwrap_or_else(|error| panic!("{op:?} into a view: {error}"));
        }
        let mut expected = vec![7.5; len];
        for (k, &x) in want.as_slice::<f64>().unwrap().iter().enumerate() {
            expected[offset + k % rows + stride * (k / rows)] = x;
        }
        assert_tensor_close(
            &download(&gpu, &root),
            &tensor_f64(vec![len], expected),
            1.0e-11,
        );
    }
}

#[test]
#[ignore = "requires CUDA"]
fn cuda_solution_into_refuses_a_host_destination_untouched() {
    assert!(gpu_available(), "CUDA test requires an available device");
    let mut gpu = gpu_backend();
    for (op, name) in [
        (Op::Inv, "inv_into"),
        (Op::Lstsq, "lstsq_into"),
        (Op::Pinv, "pinv_into"),
    ] {
        let (a, b) = op.operands::<f64>(|re, _| re);
        let (device_a, device_b) = (upload(&gpu, &a), upload(&gpu, &b));
        let shape = op
            .allocating(&device_a, &device_b, &mut gpu)
            .shape()
            .to_vec();
        let len = shape.iter().product();
        let mut host = tensor_f64(shape, vec![7.5; len]);
        let error = op
            .into(
                &device_a,
                &device_b,
                &mut gpu,
                TensorWrite::from_tensor(&mut host),
            )
            .expect_err("host destination on a CUDA engine");
        // The entry's own name: the refusal is the boundary's, not the closing writer's.
        assert!(
            matches!(&error, Error::RuntimeState { op, .. } if *op == name),
            "{op:?}: {error}"
        );
        assert_eq!(host.as_slice::<f64>().unwrap(), vec![7.5; len], "{op:?}");
    }
}

#[test]
#[ignore = "requires CUDA"]
fn cuda_full_piv_lu_solve_into_is_unsupported_and_keeps_the_destination() {
    assert!(gpu_available(), "CUDA test requires an available device");
    let mut gpu = gpu_backend();
    let a = upload(&gpu, &tensor_f64(vec![2, 2], vec![4.0, 1.0, 2.0, 3.0]));
    let b = upload(&gpu, &tensor_f64(vec![2, 1], vec![1.0, 2.0]));
    let mut out = upload(&gpu, &tensor_f64(vec![2, 1], vec![7.5; 2]));
    let error = a
        .full_piv_lu_solve_into(&b, &mut gpu, Dest::overwrite(&mut out))
        .expect_err("complete-pivot solve on CUDA");
    assert!(matches!(error, Error::Unsupported { .. }), "{error}");
    let kept = download(&gpu, &out);
    assert_eq!(kept.as_slice::<f64>().unwrap(), &[7.5; 2]);
}

/// A destination view above the dot copy ABI's rank limit is refused by `pinv_into` before the
/// SVD, and the destination keeps its guards.
#[test]
#[ignore = "requires CUDA"]
fn cuda_pinv_into_refuses_a_wide_destination_view_and_keeps_it_unchanged() {
    assert!(gpu_available(), "CUDA test requires an available device");
    let mut gpu = gpu_backend();
    // One trailing batch axis past `t4a_cuda_kernels::MAX_RANK` (25): shape rank 26.
    let mut shape = vec![2usize, 2usize];
    shape.resize(26, 1);
    let data: Vec<f64> = vec![4.0, 1.0, 2.0, 3.0];
    let a = upload(&gpu, &tensor_f64(shape.clone(), data));
    let sentinels = vec![7.5_f64; 4];
    let mut root = upload(&gpu, &tensor_f64(vec![4], sentinels.clone()));
    let mut strides = vec![1isize, 2];
    strides.resize(26, 2);
    let error = {
        let view = root
            .as_typed_mut::<f64>()
            .unwrap()
            .backend_region_view_mut(shape, strides, 0)
            .unwrap();
        TensorRead::from_tensor(&a)
            .pinv_into(
                &PinvOptions::default(),
                &mut gpu,
                Dest::overwrite(TensorWrite::from_view(tenferro_tensor::TensorViewMut::F64(
                    view,
                ))),
            )
            .expect_err("a destination view wider than the dot copy ABI")
    };
    assert!(
        matches!(&error, Error::Unsupported { op, .. } if *op == "pinv_into"),
        "{error}"
    );
    assert!(
        error.to_string().contains("destination view rank 26"),
        "{error}"
    );
    assert_eq!(
        download(&gpu, &root).as_slice::<f64>().unwrap(),
        sentinels.as_slice()
    );
}

/// A copy-closing destination is not subject to the dot copy ABI's rank limit: `norm_into`
/// writes a rank-26 destination view on CUDA, unlike `pinv_into`.
#[test]
#[ignore = "requires CUDA"]
fn cuda_norm_into_accepts_a_wide_destination_view() {
    assert!(gpu_available(), "CUDA test requires an available device");
    let mut gpu = gpu_backend();
    let rank = 26;
    let mut shape = vec![1usize; rank];
    shape[0] = 2;
    let a = upload(&gpu, &tensor_f64(shape.clone(), vec![3.0, -4.0]));
    let sentinels = vec![7.5_f64; 8];
    let mut root = upload(&gpu, &tensor_f64(vec![8], sentinels.clone()));
    let strides = vec![2isize; rank];
    {
        let view = root
            .as_typed_mut::<f64>()
            .unwrap()
            .backend_region_view_mut(shape, strides, 1)
            .unwrap();
        a.norm_into(
            &NormOptions::default().axes(Some(AxisVec::new())),
            &mut gpu,
            Dest::overwrite(TensorWrite::from_view(tenferro_tensor::TensorViewMut::F64(
                view,
            ))),
        )
        .expect("a copy-closing destination above the dot copy ABI's rank limit");
    }
    let mut expected = sentinels;
    expected[1] = 3.0;
    expected[3] = 4.0;
    assert_eq!(
        download(&gpu, &root).as_slice::<f64>().unwrap(),
        expected.as_slice()
    );
}

/// A contraction submission that reports a seal failure after its enqueue must leave the
/// destination untouched: the staged product lives in the owned temporary, and the copy into
/// `out` never runs. Without the staging, the direct write is already enqueued into `out`.
#[test]
#[ignore = "requires CUDA"]
fn cuda_pinv_into_keeps_its_destination_when_the_contraction_seal_fails_after_enqueue() {
    assert!(gpu_available(), "CUDA test requires an available device");
    let mut gpu = gpu_backend();
    let a = upload(
        &gpu,
        &tensor_f64(vec![3, 2], vec![4.0, 1.0, 0.5, 2.0, 3.0, -1.0]),
    );
    let sentinels = vec![7.5_f64; 6];
    let mut out = upload(&gpu, &tensor_f64(vec![2, 3], sentinels.clone()));
    tenferro_gpu::cuda::fail_next_contraction_seal_after_enqueue();
    let error = TensorRead::from_tensor(&a)
        .pinv_into(
            &PinvOptions::default(),
            &mut gpu,
            Dest::overwrite(TensorWrite::from_tensor(&mut out)),
        )
        .expect_err("injected contraction seal failure after enqueue");
    match &error {
        Error::RuntimeState { op, .. } | Error::RuntimeStateSource { op, .. }
            if *op == "dot_general_read" || *op == "dot_general_read_into" => {}
        _ => panic!("unexpected failure: {error}"),
    }
    assert!(
        error
            .to_string()
            .contains("injected contraction seal failure"),
        "{error}"
    );
    let kept = download(&gpu, &out);
    assert_eq!(
        kept.as_slice::<f64>().unwrap(),
        sentinels.as_slice(),
        "a failed contraction submission must leave the destination untouched"
    );
}
