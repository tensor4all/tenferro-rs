#![cfg(feature = "cuda")]

//! Hardware parity gate for the cuBLAS-backed BLAS1 session hooks.
//!
//! `vdot_read` on [`CudaEngine`] is one cuBLAS conjugate dot over the operands' compact spans.
//! `norm_squared_read` and `axpby_read_into_accum` still compose catalogue kernels. These tests
//! pin the numerics against the CPU backend, which keeps the composed reference semantics. They
//! are ignored by default; explicitly running them requires a CUDA device and fails if none is
//! available.
//!
//! The conjugation convention in `vdot_read` is the reason this file exists: a
//! `dotu`-for-`dotc` slip is invisible on real inputs and silently wrong on the
//! complex ones a Krylov loop actually feeds it.

#[path = "integration/engine_run.rs"]
mod engine_run;
use engine_run::EngineRun;
use num_complex::{Complex32, Complex64};

use tenferro_cpu::CpuEngine;
use tenferro_gpu::cuda::{download_tensor, gpu_available, upload_tensor, CudaDeviceId, CudaEngine};
use tenferro_tensor::{
    ContractionScalar, Tensor, TensorRead, TensorView, TensorViewMut, TensorWrite, TypedTensorView,
};

fn c64(re: f64, im: f64) -> Complex64 {
    Complex64::new(re, im)
}

/// Deterministic, non-degenerate complex data: distinct real and imaginary
/// parts so a conjugation or transposition error cannot cancel out.
fn sample(len: usize, seed: f64) -> Tensor {
    let data: Vec<Complex64> = (0..len)
        .map(|i| {
            let x = i as f64;
            c64(seed + 0.5 * x, 1.0 - 0.25 * x + seed)
        })
        .collect();
    Tensor::from_vec_col_major(vec![len], data).unwrap()
}

fn backends() -> Option<(CudaEngine, CpuEngine)> {
    assert!(gpu_available(), "CUDA test requires an available device");
    let cuda = CudaEngine::open(CudaDeviceId::from_ordinal(0)).unwrap();
    Some((cuda, CpuEngine::serial()))
}

fn assert_close_c64(actual: &Tensor, expected: &Tensor, what: &str) {
    let a = actual.as_slice::<Complex64>().unwrap();
    let e = expected.as_slice::<Complex64>().unwrap();
    assert_eq!(a.len(), e.len(), "{what}: length mismatch");
    for (i, (a, e)) in a.iter().zip(e.iter()).enumerate() {
        let tol = 1e-12 * (1.0 + e.norm());
        assert!(
            (a - e).norm() <= tol,
            "{what}: element {i} is {a} but CPU says {e}"
        );
    }
}

fn assert_close_f64(actual: &Tensor, expected: &Tensor, what: &str) {
    let a = actual.as_slice::<f64>().unwrap();
    let e = expected.as_slice::<f64>().unwrap();
    assert_eq!(a.len(), e.len(), "{what}: length mismatch");
    for (i, (a, e)) in a.iter().zip(e.iter()).enumerate() {
        let tol = 1e-12 * (1.0 + e.abs());
        assert!(
            (a - e).abs() <= tol,
            "{what}: element {i} is {a} but CPU says {e}"
        );
    }
}

#[test]
#[ignore = "requires CUDA"]
fn cuda_blas1_covers_all_supported_dtypes() {
    let Some((mut cuda, mut cpu)) = backends() else {
        return;
    };

    macro_rules! check {
        ($ty:ty, $scalar:ident, $real:ty, $alpha:expr, $beta:expr, $x:expr, $y:expr) => {{
            let host_x = Tensor::from_vec_col_major(vec![2], $x).unwrap();
            let host_y = Tensor::from_vec_col_major(vec![2], $y).unwrap();
            let expected_dot = cpu
                .run(|__s| {
                    __s.vdot_read(
                        TensorRead::from_tensor(&host_x),
                        TensorRead::from_tensor(&host_y),
                    )
                })
                .unwrap()
                .unwrap();
            let expected_norm = cpu
                .run(|__s| __s.norm_squared_read(TensorRead::from_tensor(&host_x)))
                .unwrap()
                .unwrap();
            let mut expected_y = host_y.duplicate().unwrap();
            cpu.run(|__s| {
                __s.axpby_read_into_accum(
                    ContractionScalar::$scalar($alpha),
                    TensorRead::from_tensor(&host_x),
                    ContractionScalar::$scalar($beta),
                    TensorWrite::from_tensor(&mut expected_y),
                )
            })
            .unwrap()
            .unwrap();

            let x = upload_tensor(cuda.runtime(), &host_x).unwrap();
            let mut y = upload_tensor(cuda.runtime(), &host_y).unwrap();
            let dot = cuda
                .run(|__s| __s.vdot_read(TensorRead::from_tensor(&x), TensorRead::from_tensor(&y)))
                .unwrap()
                .unwrap();
            let norm = cuda
                .run(|__s| __s.norm_squared_read(TensorRead::from_tensor(&x)))
                .unwrap()
                .unwrap();
            cuda.run(|__s| {
                __s.axpby_read_into_accum(
                    ContractionScalar::$scalar($alpha),
                    TensorRead::from_tensor(&x),
                    ContractionScalar::$scalar($beta),
                    TensorWrite::from_tensor(&mut y),
                )
            })
            .unwrap()
            .unwrap();

            let dot = download_tensor(cuda.runtime(), &dot).unwrap();
            let norm = download_tensor(cuda.runtime(), &norm).unwrap();
            let y = download_tensor(cuda.runtime(), &y).unwrap();
            assert_eq!(
                dot.as_slice::<$ty>().unwrap(),
                expected_dot.as_slice::<$ty>().unwrap()
            );
            assert_eq!(
                norm.as_slice::<$real>().unwrap(),
                expected_norm.as_slice::<$real>().unwrap()
            );
            assert_eq!(
                y.as_slice::<$ty>().unwrap(),
                expected_y.as_slice::<$ty>().unwrap()
            );
        }};
    }

    check!(
        f32,
        F32,
        f32,
        2.0,
        0.5,
        vec![1.0_f32, -2.0],
        vec![3.0_f32, 4.0]
    );
    check!(
        f64,
        F64,
        f64,
        2.0,
        0.5,
        vec![1.0_f64, -2.0],
        vec![3.0_f64, 4.0]
    );
    check!(
        Complex32,
        C32,
        f32,
        Complex32::new(2.0, -0.5),
        Complex32::new(0.5, 0.25),
        vec![Complex32::new(1.0, 2.0), Complex32::new(-2.0, 0.5)],
        vec![Complex32::new(3.0, -1.0), Complex32::new(4.0, 2.0)]
    );
    check!(
        Complex64,
        C64,
        f64,
        Complex64::new(2.0, -0.5),
        Complex64::new(0.5, 0.25),
        vec![Complex64::new(1.0, 2.0), Complex64::new(-2.0, 0.5)],
        vec![Complex64::new(3.0, -1.0), Complex64::new(4.0, 2.0)]
    );
}

#[test]
#[ignore = "requires CUDA"]
fn cuda_vdot_matches_cpu_and_conjugates_the_left_operand() {
    let Some((mut cuda, mut cpu)) = backends() else {
        return;
    };

    for len in [1_usize, 7, 1024] {
        let host_lhs = sample(len, 0.25);
        let host_rhs = sample(len, -1.5);

        let expected = cpu
            .run(|__s| {
                __s.vdot_read(
                    TensorRead::from_tensor(&host_lhs),
                    TensorRead::from_tensor(&host_rhs),
                )
            })
            .unwrap()
            .unwrap();

        let lhs = upload_tensor(cuda.runtime(), &host_lhs).unwrap();
        let rhs = upload_tensor(cuda.runtime(), &host_rhs).unwrap();
        let got = cuda
            .run(|__s| __s.vdot_read(TensorRead::from_tensor(&lhs), TensorRead::from_tensor(&rhs)))
            .unwrap()
            .unwrap();
        let got = download_tensor(cuda.runtime(), &got).unwrap();

        assert_close_c64(&got, &expected, &format!("vdot len={len}"));

        // Independent check of the convention itself, not just CPU agreement.
        let manual: Complex64 = host_lhs
            .as_slice::<Complex64>()
            .unwrap()
            .iter()
            .zip(host_rhs.as_slice::<Complex64>().unwrap())
            .map(|(l, r)| l.conj() * r)
            .sum();
        let got = got.as_slice::<Complex64>().unwrap()[0];
        assert!(
            (got - manual).norm() <= 1e-12 * (1.0 + manual.norm()),
            "vdot len={len} is {got} but sum(conj(l)*r) is {manual}"
        );
    }
}

/// A row-major-strided `[3, 4]` view over a column-major `[4, 3]` buffer, i.e.
/// the transpose, expressed the way the sweep code builds strided operands.
///
/// Device and host tensors take different view constructors: `backend_region_view`
/// requires a device allocation, and host storage goes through `from_slice`.
fn transposed_device_view(tensor: &Tensor) -> TensorRead<'_> {
    let Some(typed) = tensor.as_typed::<Complex64>() else {
        panic!("blas1 parity tests use C64 tensors")
    };
    let view = typed
        .backend_region_view(vec![3, 4], vec![4, 1], 0)
        .unwrap();
    TensorRead::from_view(TensorView::C64(view))
}

fn transposed_host_view(tensor: &Tensor) -> TensorRead<'_> {
    let view = TypedTensorView::from_slice(
        vec![3, 4],
        vec![4_isize, 1],
        0,
        tensor.as_slice::<Complex64>().unwrap(),
    )
    .unwrap();
    TensorRead::from_view(TensorView::C64(view))
}

/// The middle three elements of a length-5 buffer: compact, but starting at a
/// nonzero offset, which is the layout a Krylov basis slice has.
fn offset_host_view(tensor: &Tensor) -> TensorRead<'_> {
    let view = TypedTensorView::from_slice(
        vec![3],
        vec![1_isize],
        1,
        tensor.as_slice::<Complex64>().unwrap(),
    )
    .unwrap();
    TensorRead::from_view(TensorView::C64(view))
}

fn offset_device_view(tensor: &Tensor) -> TensorRead<'_> {
    let Some(typed) = tensor.as_typed::<Complex64>() else {
        panic!("blas1 parity tests use C64 tensors")
    };
    let view = typed.backend_region_view(vec![3], vec![1], 1).unwrap();
    TensorRead::from_view(TensorView::C64(view))
}

/// A `[4, 3]` column-major buffer of distinct complex entries, seeded so two
/// such buffers cannot accidentally agree.
fn grid(seed: f64) -> Tensor {
    Tensor::from_vec_col_major(
        vec![4, 3],
        (0..12)
            .map(|i| {
                let x = i as f64;
                c64(seed + 0.5 * x, 1.0 - 0.25 * x - seed)
            })
            .collect::<Vec<_>>(),
    )
    .unwrap()
}

#[test]
#[ignore = "requires CUDA"]
fn cuda_vdot_accepts_two_strided_operands() {
    let Some((mut cuda, mut cpu)) = backends() else {
        return;
    };

    // The existing strided case leaves the right operand owned and compact, so
    // it cannot catch a materialization that only ever runs on the left slot.
    let host_lhs = grid(0.25);
    let host_rhs = grid(-1.5);

    let expected = cpu
        .run(|__s| {
            __s.vdot_read(
                transposed_host_view(&host_lhs),
                transposed_host_view(&host_rhs),
            )
        })
        .unwrap()
        .unwrap();

    let lhs = upload_tensor(cuda.runtime(), &host_lhs).unwrap();
    let rhs = upload_tensor(cuda.runtime(), &host_rhs).unwrap();
    let got = cuda
        .run(|__s| __s.vdot_read(transposed_device_view(&lhs), transposed_device_view(&rhs)))
        .unwrap()
        .unwrap();
    let got = download_tensor(cuda.runtime(), &got).unwrap();

    assert_close_c64(&got, &expected, "vdot both operands transposed");

    // The convention again, independently: transposing both operands must not
    // silently cancel a conjugation error the way matched layouts can.
    let lhs_elems = host_lhs.as_slice::<Complex64>().unwrap();
    let rhs_elems = host_rhs.as_slice::<Complex64>().unwrap();
    let mut manual = c64(0.0, 0.0);
    for row in 0..3 {
        for col in 0..4 {
            let index = row * 4 + col;
            manual += lhs_elems[index].conj() * rhs_elems[index];
        }
    }
    let got = got.as_slice::<Complex64>().unwrap()[0];
    assert!(
        (got - manual).norm() <= 1e-12 * (1.0 + manual.norm()),
        "vdot both transposed is {got} but sum(conj(l)*r) is {manual}"
    );
}

#[test]
#[ignore = "requires CUDA"]
fn cuda_axpby_accepts_a_non_contiguous_read() {
    let Some((mut cuda, mut cpu)) = backends() else {
        return;
    };

    // `axpby` requires a compact destination, so only the read slot can be
    // strided. That slot has no coverage otherwise: the offset-view case is
    // compact, and the length-swept case is owned.
    let alpha = ContractionScalar::C64(c64(0.75, -1.25));
    let beta = ContractionScalar::C64(c64(-0.5, 2.0));

    let host_x = grid(0.5);
    let host_y = Tensor::from_vec_col_major(
        vec![3, 4],
        (0..12)
            .map(|i| c64(2.0 - 0.125 * i as f64, 0.5 + 0.375 * i as f64))
            .collect::<Vec<_>>(),
    )
    .unwrap();

    let mut expected = host_y.duplicate().unwrap();
    cpu.run(|__s| {
        __s.axpby_read_into_accum(
            alpha,
            transposed_host_view(&host_x),
            beta,
            TensorWrite::from_tensor(&mut expected),
        )
    })
    .unwrap()
    .unwrap();

    let x = upload_tensor(cuda.runtime(), &host_x).unwrap();
    let mut y = upload_tensor(cuda.runtime(), &host_y).unwrap();
    cuda.run(|__s| {
        __s.axpby_read_into_accum(
            alpha,
            transposed_device_view(&x),
            beta,
            TensorWrite::from_tensor(&mut y),
        )
    })
    .unwrap()
    .unwrap();
    let got = download_tensor(cuda.runtime(), &y).unwrap();

    assert_close_c64(&got, &expected, "axpby transposed read");
}

#[test]
#[ignore = "requires CUDA"]
fn cuda_reductions_accept_compact_views_with_offsets() {
    let Some((mut cuda, mut cpu)) = backends() else {
        return;
    };

    // A compact view at a nonzero offset is the shape a Krylov basis slice
    // takes. It is contiguous, so it skips the materialization path and hands
    // cuBLAS an offset pointer directly: the arithmetic that offset needs is
    // what this pins. The sentinel ends must not enter either result.
    let host = Tensor::from_vec_col_major(
        vec![5],
        vec![
            c64(99.0, -99.0),
            c64(1.0, 2.0),
            c64(-3.0, 4.0),
            c64(0.5, -1.5),
            c64(98.0, -98.0),
        ],
    )
    .unwrap();
    let host_other = Tensor::from_vec_col_major(
        vec![5],
        vec![
            c64(-97.0, 97.0),
            c64(2.0, -0.5),
            c64(1.5, 3.0),
            c64(-2.5, 0.25),
            c64(-96.0, 96.0),
        ],
    )
    .unwrap();

    let expected_dot = cpu
        .run(|__s| __s.vdot_read(offset_host_view(&host), offset_host_view(&host_other)))
        .unwrap()
        .unwrap();
    let expected_norm = cpu
        .run(|__s| __s.norm_squared_read(offset_host_view(&host)))
        .unwrap()
        .unwrap();

    let device = upload_tensor(cuda.runtime(), &host).unwrap();
    let device_other = upload_tensor(cuda.runtime(), &host_other).unwrap();

    let dot = cuda
        .run(|__s| {
            __s.vdot_read(
                offset_device_view(&device),
                offset_device_view(&device_other),
            )
        })
        .unwrap()
        .unwrap();
    let dot = download_tensor(cuda.runtime(), &dot).unwrap();
    assert_close_c64(&dot, &expected_dot, "vdot compact offset view");

    let norm = cuda
        .run(|__s| __s.norm_squared_read(offset_device_view(&device)))
        .unwrap()
        .unwrap();
    let norm = download_tensor(cuda.runtime(), &norm).unwrap();
    assert_close_f64(&norm, &expected_norm, "norm_squared compact offset view");

    // A wrong offset would fold a sentinel in; both results are far too small
    // for that to hide inside the tolerance above.
    let norm = norm.as_slice::<f64>().unwrap()[0];
    assert!(
        norm < 100.0,
        "norm_squared over the offset slice is {norm}, which means a sentinel \
         element outside the view was read"
    );
}

#[test]
#[ignore = "requires CUDA"]
fn cuda_reductions_accept_a_non_contiguous_read() {
    let Some((mut cuda, mut cpu)) = backends() else {
        return;
    };

    // The cuBLAS path must canonicalize a strided operand on the device rather
    // than reading the underlying storage order.
    let host = Tensor::from_vec_col_major(
        vec![4, 3],
        (0..12)
            .map(|i| c64(i as f64, 3.0 - 0.5 * i as f64))
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let other = Tensor::from_vec_col_major(
        vec![3, 4],
        (0..12)
            .map(|i| c64(0.75 + 0.5 * i as f64, 1.0 - 0.25 * i as f64))
            .collect::<Vec<_>>(),
    )
    .unwrap();

    let expected = cpu
        .run(|__s| __s.vdot_read(transposed_host_view(&host), TensorRead::from_tensor(&other)))
        .unwrap()
        .unwrap();

    let device = upload_tensor(cuda.runtime(), &host).unwrap();
    let device_other = upload_tensor(cuda.runtime(), &other).unwrap();
    let got = cuda
        .run(|__s| {
            __s.vdot_read(
                transposed_device_view(&device),
                TensorRead::from_tensor(&device_other),
            )
        })
        .unwrap()
        .unwrap();
    let got = download_tensor(cuda.runtime(), &got).unwrap();

    assert_close_c64(&got, &expected, "vdot transposed");

    let expected = cpu
        .run(|__s| __s.norm_squared_read(transposed_host_view(&host)))
        .unwrap()
        .unwrap();
    let got = cuda
        .run(|__s| __s.norm_squared_read(transposed_device_view(&device)))
        .unwrap()
        .unwrap();
    let got = download_tensor(cuda.runtime(), &got).unwrap();
    assert_close_f64(&got, &expected, "norm_squared transposed");
}

#[test]
#[ignore = "requires CUDA"]
fn cuda_norm_squared_matches_cpu() {
    let Some((mut cuda, mut cpu)) = backends() else {
        return;
    };

    for len in [1_usize, 5, 4096] {
        let host = sample(len, 0.125);
        let expected = cpu
            .run(|__s| __s.norm_squared_read(TensorRead::from_tensor(&host)))
            .unwrap()
            .unwrap();

        let device = upload_tensor(cuda.runtime(), &host).unwrap();
        let got = cuda
            .run(|__s| __s.norm_squared_read(TensorRead::from_tensor(&device)))
            .unwrap()
            .unwrap();
        let got = download_tensor(cuda.runtime(), &got).unwrap();

        assert_close_f64(&got, &expected, &format!("norm_squared len={len}"));

        let manual: f64 = host
            .as_slice::<Complex64>()
            .unwrap()
            .iter()
            .map(|z| z.norm_sqr())
            .sum();
        let got = got.as_slice::<f64>().unwrap()[0];
        assert!(
            (got - manual).abs() <= 1e-12 * (1.0 + manual),
            "norm_squared len={len} is {got} but sum(|z|^2) is {manual}"
        );
    }
}

#[test]
#[ignore = "requires CUDA"]
fn cuda_axpby_matches_cpu_with_complex_coefficients() {
    let Some((mut cuda, mut cpu)) = backends() else {
        return;
    };

    let alpha = ContractionScalar::C64(c64(0.75, -1.25));
    let beta = ContractionScalar::C64(c64(-0.5, 2.0));

    for len in [1_usize, 9, 2048] {
        let host_x = sample(len, 0.5);
        let host_y = sample(len, -0.25);

        let mut expected = sample(len, -0.25);
        cpu.run(|__s| {
            __s.axpby_read_into_accum(
                alpha,
                TensorRead::from_tensor(&host_x),
                beta,
                TensorWrite::from_tensor(&mut expected),
            )
        })
        .unwrap()
        .unwrap();

        let x = upload_tensor(cuda.runtime(), &host_x).unwrap();
        let mut y = upload_tensor(cuda.runtime(), &host_y).unwrap();
        cuda.run(|__s| {
            __s.axpby_read_into_accum(
                alpha,
                TensorRead::from_tensor(&x),
                beta,
                TensorWrite::from_tensor(&mut y),
            )
        })
        .unwrap()
        .unwrap();
        let got = download_tensor(cuda.runtime(), &y).unwrap();

        assert_close_c64(&got, &expected, &format!("axpby len={len}"));
    }
}

#[test]
#[ignore = "requires CUDA"]
fn cuda_axpby_accepts_compact_views_with_offsets() {
    let Some((mut cuda, _)) = backends() else {
        return;
    };

    let host_x = Tensor::from_vec_col_major(
        vec![4],
        vec![
            c64(99.0, 0.0),
            c64(1.0, 2.0),
            c64(-3.0, 4.0),
            c64(98.0, 0.0),
        ],
    )
    .unwrap();
    let host_y = Tensor::from_vec_col_major(
        vec![4],
        vec![
            c64(97.0, 0.0),
            c64(5.0, -1.0),
            c64(2.0, 3.0),
            c64(96.0, 0.0),
        ],
    )
    .unwrap();
    let x = upload_tensor(cuda.runtime(), &host_x).unwrap();
    let mut y = upload_tensor(cuda.runtime(), &host_y).unwrap();
    let Some(x) = x.as_typed::<Complex64>() else {
        unreachable!("test input is C64")
    };
    let Some(y_typed) = y.as_typed_mut::<Complex64>() else {
        unreachable!("test output is C64")
    };
    let x_view = x.backend_region_view(vec![2], vec![1], 1).unwrap();
    let y_view = y_typed
        .backend_region_view_mut(vec![2], vec![1], 1)
        .unwrap();
    cuda.run(|__s| {
        __s.axpby_read_into_accum(
            ContractionScalar::C64(c64(2.0, 0.0)),
            TensorRead::from_view(TensorView::C64(x_view)),
            ContractionScalar::C64(c64(0.5, 0.0)),
            TensorWrite::from_view(TensorViewMut::C64(y_view)),
        )
    })
    .unwrap()
    .unwrap();

    let got = download_tensor(cuda.runtime(), &y).unwrap();
    assert_eq!(
        got.as_slice::<Complex64>().unwrap(),
        &[
            c64(97.0, 0.0),
            c64(4.5, 3.5),
            c64(-5.0, 9.5),
            c64(96.0, 0.0)
        ]
    );
}

/// A strided/offset destination region inside a larger device allocation
/// accumulates in place, leaving the surrounding elements byte-for-byte
/// unchanged and matching the CPU result for the same region layout.
///
/// The 2x2 region starts at offset 5 of a `[4, 3]` column-major allocation with
/// strides `(1, 4)`, so it is neither compact nor a contiguous span: only the
/// native strided-update kernel can address it. Both the compact-read and the
/// strided-read case are covered, so the kernel's destination addressing is
/// exercised on both entries.
#[test]
#[ignore = "requires CUDA"]
fn cuda_axpby_accepts_strided_destination_regions() {
    let Some((mut cuda, _)) = backends() else {
        return;
    };

    let alpha = c64(0.75, -1.25);
    let beta = c64(-0.5, 2.0);
    // Destination region [5, 6, 9, 10] of the [4, 3] column-major allocation.
    let region = [5_usize, 6, 9, 10];

    let host_destination = Tensor::from_vec_col_major(
        vec![4, 3],
        (0..12)
            .map(|i| c64(10.0 + i as f64, -1.0 + 0.25 * i as f64))
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let destination_before = host_destination.as_slice::<Complex64>().unwrap().to_vec();

    // Case 1: compact x, strided destination.
    let host_x = Tensor::from_vec_col_major(
        vec![2, 2],
        vec![c64(1.0, 0.5), c64(2.0, -0.5), c64(3.0, 1.5), c64(4.0, -1.5)],
    )
    .unwrap();
    let x = upload_tensor(cuda.runtime(), &host_x).unwrap();
    let mut y = upload_tensor(cuda.runtime(), &host_destination).unwrap();
    {
        let Some(y_typed) = y.as_typed_mut::<Complex64>() else {
            unreachable!("test output is C64")
        };
        let y_region = y_typed
            .backend_region_view_mut(vec![2, 2], vec![1, 4], 5)
            .unwrap();
        cuda.run(|__s| {
            __s.axpby_read_into_accum(
                ContractionScalar::C64(alpha),
                TensorRead::from_tensor(&x),
                ContractionScalar::C64(beta),
                TensorWrite::from_view(TensorViewMut::C64(y_region)),
            )
        })
        .unwrap()
        .unwrap();
    }

    let mut expected = destination_before.clone();
    for (position, &index) in region.iter().enumerate() {
        expected[index] = alpha * host_x.as_slice::<Complex64>().unwrap()[position]
            + beta * destination_before[index];
    }
    let got = download_tensor(cuda.runtime(), &y).unwrap();
    assert_close_c64(
        &got,
        &Tensor::from_vec_col_major(vec![4, 3], expected.clone()).unwrap(),
        "axpby compact read into a strided destination region",
    );

    // Case 2: strided x, strided destination.
    let host_source = Tensor::from_vec_col_major(
        vec![4, 3],
        (0..12)
            .map(|i| c64(-1.0 - 0.5 * i as f64, 0.75 + 0.125 * i as f64))
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let source = upload_tensor(cuda.runtime(), &host_source).unwrap();
    let mut y = upload_tensor(cuda.runtime(), &host_destination).unwrap();
    {
        let Some(source_typed) = source.as_typed::<Complex64>() else {
            unreachable!("test input is C64")
        };
        let source_region = source_typed
            .backend_region_view(vec![2, 2], vec![1, 4], 1)
            .unwrap();
        let Some(y_typed) = y.as_typed_mut::<Complex64>() else {
            unreachable!("test output is C64")
        };
        let y_region = y_typed
            .backend_region_view_mut(vec![2, 2], vec![1, 4], 5)
            .unwrap();
        cuda.run(|__s| {
            __s.axpby_read_into_accum(
                ContractionScalar::C64(alpha),
                TensorRead::from_view(TensorView::C64(source_region)),
                ContractionScalar::C64(beta),
                TensorWrite::from_view(TensorViewMut::C64(y_region)),
            )
        })
        .unwrap()
        .unwrap();
    }

    let source_values = host_source.as_slice::<Complex64>().unwrap();
    let source_region_indices = [1_usize, 2, 5, 6];
    for (position, &index) in region.iter().enumerate() {
        expected[index] = alpha * source_values[source_region_indices[position]]
            + beta * destination_before[index];
    }
    let got = download_tensor(cuda.runtime(), &y).unwrap();
    assert_close_c64(
        &got,
        &Tensor::from_vec_col_major(vec![4, 3], expected).unwrap(),
        "axpby strided read into a strided destination region",
    );
}

#[test]
#[ignore = "requires CUDA"]
fn cuda_blas1_cross_thread_operands_observe_vendor_writes() {
    let Some((cuda, _)) = backends() else {
        return;
    };

    let host_x = Tensor::from_vec_col_major(vec![2], vec![1.0_f64, -2.0]).unwrap();
    let host_y = Tensor::from_vec_col_major(vec![2], vec![3.0_f64, 4.0]).unwrap();
    let x = upload_tensor(cuda.runtime(), &host_x).unwrap();
    let mut y = upload_tensor(cuda.runtime(), &host_y).unwrap();
    let mut worker = cuda;

    let (dot, y) = std::thread::spawn(move || {
        let dot = worker
            .run(|__s| __s.vdot_read(TensorRead::from_tensor(&x), TensorRead::from_tensor(&y)))
            .unwrap()
            .unwrap();
        worker
            .run(|__s| {
                __s.axpby_read_into_accum(
                    ContractionScalar::F64(2.0),
                    TensorRead::from_tensor(&x),
                    ContractionScalar::F64(0.5),
                    TensorWrite::from_tensor(&mut y),
                )
            })
            .unwrap()
            .unwrap();
        (
            download_tensor(worker.runtime(), &dot).unwrap(),
            download_tensor(worker.runtime(), &y).unwrap(),
        )
    })
    .join()
    .unwrap();

    assert_eq!(dot.as_slice::<f64>().unwrap(), &[-5.0]);
    assert_eq!(y.as_slice::<f64>().unwrap(), &[3.5, -2.0]);
}

#[test]
#[ignore = "requires CUDA"]
fn cuda_blas1_handles_empty_inputs() {
    let Some((mut cuda, _)) = backends() else {
        return;
    };

    let host = Tensor::from_vec_col_major(vec![0], Vec::<Complex64>::new()).unwrap();
    let device = upload_tensor(cuda.runtime(), &host).unwrap();

    let dot = cuda
        .run(|__s| {
            __s.vdot_read(
                TensorRead::from_tensor(&device),
                TensorRead::from_tensor(&device),
            )
        })
        .unwrap()
        .unwrap();
    let dot = download_tensor(cuda.runtime(), &dot).unwrap();
    assert_eq!(dot.as_slice::<Complex64>().unwrap(), &[c64(0.0, 0.0)]);

    let norm = cuda
        .run(|__s| __s.norm_squared_read(TensorRead::from_tensor(&device)))
        .unwrap()
        .unwrap();
    let norm = download_tensor(cuda.runtime(), &norm).unwrap();
    assert_eq!(norm.as_slice::<f64>().unwrap(), &[0.0]);

    let mut out = upload_tensor(cuda.runtime(), &host).unwrap();
    cuda.run(|__s| {
        __s.axpby_read_into_accum(
            ContractionScalar::C64(c64(2.0, -1.0)),
            TensorRead::from_tensor(&device),
            ContractionScalar::C64(c64(0.5, 1.0)),
            TensorWrite::from_tensor(&mut out),
        )
    })
    .unwrap()
    .unwrap();
    let out = download_tensor(cuda.runtime(), &out).unwrap();
    assert!(out.as_slice::<Complex64>().unwrap().is_empty());
}

/// A `[4, 3]` column-major buffer of distinct `f64` entries: the real-width twin of
/// [`grid`], seeded so two such buffers cannot accidentally agree.
fn real_grid(seed: f64) -> Tensor {
    Tensor::from_vec_col_major(
        vec![4, 3],
        (0..12)
            .map(|i| seed + 0.5 * i as f64 - 0.25 * (i * i) as f64)
            .collect::<Vec<_>>(),
    )
    .unwrap()
}

/// The transposed `[3, 4]` region of [`real_grid`], as the row-major-strided operand a
/// reshape-then-transpose hands a sweep.
fn real_transposed_device_view(tensor: &Tensor) -> TensorRead<'_> {
    let Some(typed) = tensor.as_typed::<f64>() else {
        panic!("real-layout tests use F64 tensors")
    };
    let view = typed
        .backend_region_view(vec![3, 4], vec![4, 1], 0)
        .unwrap();
    TensorRead::from_view(TensorView::F64(view))
}

fn real_transposed_host_view(tensor: &Tensor) -> TensorRead<'_> {
    let view = TypedTensorView::from_slice(
        vec![3, 4],
        vec![4_isize, 1],
        0,
        tensor.as_slice::<f64>().unwrap(),
    )
    .unwrap();
    TensorRead::from_view(TensorView::F64(view))
}

/// The last three elements of a length-5 buffer: compact, but starting at a nonzero offset.
fn real_offset_device_view(tensor: &Tensor) -> TensorRead<'_> {
    let Some(typed) = tensor.as_typed::<f64>() else {
        panic!("real-layout tests use F64 tensors")
    };
    let view = typed.backend_region_view(vec![3], vec![1], 2).unwrap();
    TensorRead::from_view(TensorView::F64(view))
}

fn real_offset_host_view(tensor: &Tensor) -> TensorRead<'_> {
    let view =
        TypedTensorView::from_slice(vec![3], vec![1_isize], 2, tensor.as_slice::<f64>().unwrap())
            .unwrap();
    TensorRead::from_view(TensorView::F64(view))
}

/// The transposed `[3, 4]` region of [`real_grid`] as its own compact `[3, 4]` tensor: the
/// same logical entries the transposed view names, for a cross-layout parity operand.
fn real_transposed_compact(tensor: &Tensor) -> Tensor {
    let values = tensor.as_slice::<f64>().unwrap();
    let mut transposed = vec![0.0_f64; 12];
    for row in 0..3 {
        for col in 0..4 {
            transposed[row + 3 * col] = values[row * 4 + col];
        }
    }
    Tensor::from_vec_col_major(vec![3, 4], transposed).unwrap()
}

#[test]
#[ignore = "requires CUDA"]
fn cuda_vdot_real_operands_match_cpu_on_strided_and_offset_layouts() {
    let Some((mut cuda, mut cpu)) = backends() else {
        return;
    };

    let host_lhs = real_grid(0.25);
    let host_rhs = real_grid(-1.5);
    let lhs = upload_tensor(cuda.runtime(), &host_lhs).unwrap();
    let rhs = upload_tensor(cuda.runtime(), &host_rhs).unwrap();

    // Both operands transposed: the layout a `dot_general` sweep actually reaches.
    let expected = cpu
        .run(|__s| {
            __s.vdot_read(
                real_transposed_host_view(&host_lhs),
                real_transposed_host_view(&host_rhs),
            )
        })
        .unwrap()
        .unwrap();
    let got = cuda
        .run(|__s| {
            __s.vdot_read(
                real_transposed_device_view(&lhs),
                real_transposed_device_view(&rhs),
            )
        })
        .unwrap()
        .unwrap();
    let got = download_tensor(cuda.runtime(), &got).unwrap();
    assert_close_f64(&got, &expected, "f64 vdot both operands transposed");

    // The value itself, not only CPU agreement: conjugation is the identity here, so the
    // transposed span must fold to the plain sum of products in transposed order.
    let (le, re) = (
        host_lhs.as_slice::<f64>().unwrap(),
        host_rhs.as_slice::<f64>().unwrap(),
    );
    let mut manual = 0.0_f64;
    for row in 0..3 {
        for col in 0..4 {
            manual += le[row * 4 + col] * re[row * 4 + col];
        }
    }
    assert!(
        (got.as_slice::<f64>().unwrap()[0] - manual).abs() <= 1e-9 * (1.0 + manual.abs()),
        "f64 transposed vdot is {} but the manual sum is {manual}",
        got.as_slice::<f64>().unwrap()[0]
    );

    // Compact views with an offset: the Krylov basis-slice shape.
    let host_a = Tensor::from_vec_col_major(vec![5], vec![1.5_f64, -2.0, 3.25, 0.5, -4.0]).unwrap();
    let host_b = Tensor::from_vec_col_major(vec![5], vec![0.25_f64, 2.0, -1.5, 4.5, 0.75]).unwrap();
    let expected = cpu
        .run(|__s| {
            __s.vdot_read(
                real_offset_host_view(&host_a),
                real_offset_host_view(&host_b),
            )
        })
        .unwrap()
        .unwrap();
    let a = upload_tensor(cuda.runtime(), &host_a).unwrap();
    let b = upload_tensor(cuda.runtime(), &host_b).unwrap();
    let got = cuda
        .run(|__s| __s.vdot_read(real_offset_device_view(&a), real_offset_device_view(&b)))
        .unwrap()
        .unwrap();
    let got = download_tensor(cuda.runtime(), &got).unwrap();
    assert_close_f64(&got, &expected, "f64 vdot both operands offset");

    // An owned compact operand on one side and a strided view on the other keeps one staged
    // copy and must fold the same way.
    let host_lhs_compact = real_transposed_compact(&host_lhs);
    let lhs_compact = upload_tensor(cuda.runtime(), &host_lhs_compact).unwrap();
    let expected = cpu
        .run(|__s| {
            __s.vdot_read(
                TensorRead::from_tensor(&host_lhs_compact),
                real_transposed_host_view(&host_rhs),
            )
        })
        .unwrap()
        .unwrap();
    let got = cuda
        .run(|__s| {
            __s.vdot_read(
                TensorRead::from_tensor(&lhs_compact),
                real_transposed_device_view(&rhs),
            )
        })
        .unwrap()
        .unwrap();
    let got = download_tensor(cuda.runtime(), &got).unwrap();
    assert_close_f64(
        &got,
        &expected,
        "f64 vdot owned lhs against a transposed rhs",
    );
}

#[test]
#[ignore = "requires CUDA"]
fn cuda_vdot_handles_rank_zero_operands() {
    let Some((mut cuda, mut cpu)) = backends() else {
        return;
    };

    let host_lhs = Tensor::from_vec_col_major(vec![], vec![3.0_f64]).unwrap();
    let host_rhs = Tensor::from_vec_col_major(vec![], vec![4.0_f64]).unwrap();
    let expected = cpu
        .run(|__s| {
            __s.vdot_read(
                TensorRead::from_tensor(&host_lhs),
                TensorRead::from_tensor(&host_rhs),
            )
        })
        .unwrap()
        .unwrap();
    let lhs = upload_tensor(cuda.runtime(), &host_lhs).unwrap();
    let rhs = upload_tensor(cuda.runtime(), &host_rhs).unwrap();
    let got = cuda
        .run(|__s| __s.vdot_read(TensorRead::from_tensor(&lhs), TensorRead::from_tensor(&rhs)))
        .unwrap()
        .unwrap();
    let got = download_tensor(cuda.runtime(), &got).unwrap();
    assert_close_f64(&got, &expected, "f64 vdot rank 0");
    assert_eq!(got.shape(), &[] as &[usize]);
    assert_eq!(got.as_slice::<f64>().unwrap(), &[12.0]);
}

/// `vdot_read` over two compact operands is one vendor submission, **no** catalogue launch, and
/// no stream drain: a re-composed `conj` -> `mul` -> `reduce` chain admits one launch per stage,
/// which is the regression this test exists to catch (#2624). The stages that composition used
/// are counted here as well, so a counter that quietly stopped counting cannot make the first
/// assertion pass vacuously.
#[test]
#[ignore = "requires CUDA"]
fn cuda_vdot_over_compact_operands_admits_no_catalogue_launch() {
    let Some((mut cuda, _)) = backends() else {
        return;
    };

    // Complex operands, so the control's `conj` stage is a launch and not the real-dtype no-op.
    let host_lhs = sample(1024, 0.25);
    let host_rhs = sample(1024, -1.5);
    let lhs = upload_tensor(cuda.runtime(), &host_lhs).unwrap();
    let rhs = upload_tensor(cuda.runtime(), &host_rhs).unwrap();

    let launches = |cuda: &CudaEngine| {
        cuda.runtime()
            .stats()
            .expect("runtime stats")
            .retirement
            .launches
    };
    let (before, waits) = (launches(&cuda), cuda.runtime().stream_waits());
    let dot = cuda
        .run(|__s| __s.vdot_read(TensorRead::from_tensor(&lhs), TensorRead::from_tensor(&rhs)))
        .unwrap()
        .unwrap();
    assert_eq!(
        launches(&cuda) - before,
        0,
        "a compact vdot must admit no catalogue launch: cuBLAS is the whole call"
    );
    assert_eq!(
        cuda.runtime().stream_waits() - waits,
        0,
        "a compact vdot must not drain the stream"
    );
    drop(dot);

    let before = launches(&cuda);
    let conjugated = cuda
        .run(|__s| __s.conj_read(TensorRead::from_tensor(&lhs)))
        .unwrap()
        .unwrap();
    let _product = cuda
        .run(|__s| {
            __s.mul_read(
                TensorRead::from_tensor(&conjugated),
                TensorRead::from_tensor(&rhs),
            )
        })
        .unwrap()
        .unwrap();
    let composed = launches(&cuda) - before;
    assert!(
        composed >= 2,
        "the composition's conj and mul admit {composed} launches; the launch counter is not live"
    );
}
